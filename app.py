import io
import time
import os
import tempfile
from typing import Tuple, Dict, Any

from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename

import numpy as np
from PIL import Image
import pydicom

import torch
import torch.nn.functional as F

import torchxrayvision as xrv  # pretrained clinical CXR models

# ---------- CONFIG ----------
ALLOWED_IMAGE_EXTS = {"png", "jpg", "jpeg"}
ALLOWED_DICOM_EXTS = {"dcm"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "densenet121-res224-all"  # pretrained identifier used by torchxrayvision
INPUT_SIZE = 224  # model resolution (res224)
# ----------------------------

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_BYTES + 1024  # slightly above limit

# ---------- GLOBAL MODEL LOAD (warm load once) ----------
print("Loading model on", DEVICE)
model = xrv.models.get_model(MODEL_NAME)
model = model.to(DEVICE)
model.eval()

# get labels (torchxrayvision stores labels in model.pathologies)
try:
    MODEL_LABELS = model.pathologies
except Exception:
    MODEL_LABELS = [
        "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
        "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass",
        "Nodule", "Pleural_Thickening", "Pneumothorax", "Pneumonia",
        "No Finding", "Other", "Support Devices", "Calcification"
    ]

print("Model labels:", MODEL_LABELS)


# ---------- HELPERS ----------
def allowed_file(filename: str) -> bool:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return ext in ALLOWED_IMAGE_EXTS or ext in ALLOWED_DICOM_EXTS


def get_ext(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def read_dicom_and_deidentify(file_stream) -> Image.Image:
    """Read DICOM from file stream, remove metadata, return PIL Image (grayscale)."""
    ds = pydicom.dcmread(file_stream, force=True)
    # de-identify: remove most patient-specific tags (basic)
    for tag in list(ds.dir()):
        try:
            if tag.lower() in ("pixel_array", "pixeldata", "pixel_data"):
                continue
            if hasattr(ds, tag):
                delattr(ds, tag)
        except Exception:
            pass

    arr = ds.pixel_array.astype(np.float32)
    # normalize to 0-255
    arr = arr - np.min(arr)
    if np.max(arr) != 0:
        arr = arr / np.max(arr) * 255.0
    arr = arr.clip(0, 255).astype(np.uint8)

    # ensure single channel
    if arr.ndim == 2:
        pil = Image.fromarray(arr).convert("L")
    else:
        pil = Image.fromarray(arr).convert("L")
    return pil


def open_image_from_file_storage(fs) -> Image.Image:
    """Open either normal image or dicom file storage and return PIL Image (grayscale or RGB)."""
    filename = secure_filename(fs.filename)
    ext = get_ext(filename)

    # quickly check size: Werkzeug already blocks > MAX_CONTENT_LENGTH, but check stream length if available
    fs.stream.seek(0, os.SEEK_END)
    size = fs.stream.tell()
    fs.stream.seek(0)
    if size > MAX_FILE_SIZE_BYTES:
        raise ValueError("File too large (>10 MB)")

    if ext in ALLOWED_DICOM_EXTS:
        return read_dicom_and_deidentify(fs.stream)
    else:
        img_bytes = fs.read()
        img = Image.open(io.BytesIO(img_bytes))
        # if grayscale image, keep L; otherwise return RGB (we will convert to L in preprocess)
        return img


def preprocess_for_model(pil_img: Image.Image) -> Tuple[torch.Tensor, Image.Image]:
    """
    For torchxrayvision pretrained models:
    - Expect single-channel (1xH x W) input.
    Returns:
      - tensor on DEVICE shaped (1, 1, INPUT_SIZE, INPUT_SIZE)
      - resized PIL image (grayscale converted to 'L') for visualization
    """
    # Convert to grayscale L mode if not already
    if pil_img.mode != "L":
        pil_img_l = pil_img.convert("L")
    else:
        pil_img_l = pil_img

    # Resize (PIL)
    pil_resized = pil_img_l.resize((INPUT_SIZE, INPUT_SIZE))

    # Convert to numpy (H, W) float32
    img_arr = np.array(pil_resized).astype(np.float32)

    # Normalize similar to torchxrayvision expectations:
    # many torchxrayvision models expect pixel values in range 0..1 or normalized in dataset-specific ways.
    # We'll scale to [0,1].
    img_arr = img_arr / 255.0

    # Add channel dimension -> (1, H, W)
    img_arr = img_arr[None, :, :]

    # Convert to tensor and add batch dim -> (1, 1, H, W)
    t = torch.from_numpy(img_arr).unsqueeze(0).to(DEVICE).float()

    return t, pil_resized


def predict_and_explain(input_tensor: torch.Tensor, pil_for_overlay: Image.Image, explain_top_k: int = 1) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """
    Run model prediction and produce Grad-CAM for top predicted class.
    Returns (probs_dict, explain_info)
    explain_info contains: chosen_index, chosen_label, probability, heatmap (HxW), overlay_png_bytes
    """
    # Inference
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits).cpu().numpy()[0]

    probs_dict = {label: float(probs[i]) for i, label in enumerate(MODEL_LABELS[: len(probs)])}

    top_idx = int(np.argmax(probs))
    explain_info = {"chosen_index": top_idx, "chosen_label": MODEL_LABELS[top_idx], "probability": float(probs[top_idx])}

    # Grad-CAM implementation
    heatmap = compute_gradcam(input_tensor, target_class=top_idx)
    explain_info["heatmap"] = heatmap  # HxW float32 0..1

    # Create overlay image (use the resized PIL grayscale image, convert to RGB for display)
    pil_rgb = pil_for_overlay.convert("RGB")
    overlay = overlay_heatmap_on_image(pil_rgb, heatmap)

    buf = io.BytesIO()
    overlay.save(buf, format="PNG")
    buf.seek(0)
    explain_info["overlay_png_bytes"] = buf.read()

    return probs_dict, explain_info


def compute_gradcam(input_tensor: torch.Tensor, target_class: int) -> np.ndarray:
    """
    Generic Grad-CAM:
      - find last conv layer in model
      - register forward hook to capture activations and backward hook to capture gradients
      - compute weights = global avg pooling of grads, combine with activations to get CAM
    Returns resized heatmap (H x W) normalized 0..1 matching INPUT_SIZE.
    """
    activations = {}
    gradients = {}

    # find last Conv2d
    last_conv = None
    for name, module in reversed(list(model.named_modules())):
        if isinstance(module, torch.nn.Conv2d):
            last_conv = (name, module)
            break
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found in model for Grad-CAM")

    layer_name, layer_module = last_conv

    def forward_hook(module, inp, out):
        activations["value"] = out.detach()

    def backward_hook(module, grad_in, grad_out):
        # grad_out is a tuple; take the first element
        gradients["value"] = grad_out[0].detach()

    fh = layer_module.register_forward_hook(forward_hook)
    bh = layer_module.register_backward_hook(backward_hook)

    model.zero_grad()
    output = model(input_tensor)  # logits

    # Take the logit corresponding to target_class and backprop
    score = output[0, target_class]
    score.backward(retain_graph=False)

    # cleanup hooks
    fh.remove()
    bh.remove()

    activ = activations["value"][0]  # C x H x W
    grads = gradients["value"][0]  # C x H x W

    weights = grads.mean(dim=(1, 2))  # C
    cam = (weights[:, None, None] * activ).sum(dim=0).cpu().numpy()
    cam = np.maximum(cam, 0)
    if cam.max() != 0:
        cam = cam / cam.max()
    else:
        cam = cam * 0.0

    # resize cam to INPUT_SIZE x INPUT_SIZE
    cam_img = Image.fromarray(np.uint8(cam * 255)).resize((INPUT_SIZE, INPUT_SIZE), resample=Image.BILINEAR)
    cam_np = np.array(cam_img).astype(np.float32) / 255.0
    return cam_np


def overlay_heatmap_on_image(pil_img: Image.Image, heatmap: np.ndarray, alpha=0.5) -> Image.Image:
    """Overlay heatmap (H x W float 0..1) on top of pil_img (RGB). Returns RGB image."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    heatmap_uint8 = np.uint8(heatmap * 255)
    heat = Image.fromarray(heatmap_uint8).convert("L").resize(pil_img.size)
    h_arr = np.array(heat).astype(np.uint8)

    rgba = np.zeros((h_arr.shape[0], h_arr.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 0] = 255  # red channel
    rgba[:, :, 3] = (h_arr * int(alpha * 255)).astype(np.uint8)  # alpha
    heat_colored = Image.fromarray(rgba, mode="RGBA")

    base = pil_img.convert("RGBA")
    combined = Image.alpha_composite(base, heat_colored)
    return combined.convert("RGB")


# ---------- ROUTES ----------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_ui():
    # handle file upload from form and render results page
    if "image" not in request.files:
        return render_template("index.html", error="No file part in request")
    fs = request.files["image"]
    if fs.filename == "":
        return render_template("index.html", error="No file selected")
    if not allowed_file(fs.filename):
        return render_template("index.html", error="Unsupported file type")

    filename = secure_filename(fs.filename)
    try:
        t0 = time.time()
        pil_image = open_image_from_file_storage(fs)
        t1 = time.time()
        tensor, pil_resized = preprocess_for_model(pil_image)
        t2 = time.time()
        probs_dict, explain_info = predict_and_explain(tensor, pil_resized)
        t3 = time.time()

        # Save overlay into static/tmp and create URL
        overlay_bytes = explain_info["overlay_png_bytes"]
        static_tmp_dir = os.path.join(app.root_path, "static", "tmp")
        os.makedirs(static_tmp_dir, exist_ok=True)

        # create a safe filename
        base_name = secure_filename(f"{int(time.time())}_{filename}")
        out_name = base_name + ".png"
        dest_path = os.path.join(static_tmp_dir, out_name)
        with open(dest_path, "wb") as f:
            f.write(overlay_bytes)

        overlay_url = url_for("static", filename=f"tmp/{out_name}")

        latency = {
            "preprocess_time_s": round(t2 - t1, 4),
            "inference_time_s": round(t3 - t2, 4),
            "total_time_s": round(t3 - t0, 4),
        }

        sorted_probs = sorted(probs_dict.items(), key=lambda kv: kv[1], reverse=True)

        return render_template(
            "result.html",
            filename=filename,
            probs=sorted_probs,
            overlay_url=overlay_url,
            chosen_label=explain_info["chosen_label"],
            chosen_prob=explain_info["probability"],
            latency=latency,
        )
    except ValueError as e:
        return render_template("index.html", error=str(e))
    except Exception as e:
        return render_template("index.html", error="Error processing image: " + str(e))


@app.route("/api/predict", methods=["POST"])
def predict_api():
    """JSON REST API. Returns probabilities and latency; optionally returns heatmap base64 PNG."""
    if "file" not in request.files:
        return jsonify({"error": "No file part 'file' in request"}), 400
    fs = request.files["file"]
    if fs.filename == "":
        return jsonify({"error": "No file selected"}), 400
    if not allowed_file(fs.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    include_overlay = request.form.get("overlay", "false").lower() in ("1", "true", "yes")

    try:
        t0 = time.time()
        pil_image = open_image_from_file_storage(fs)
        t1 = time.time()
        tensor, pil_resized = preprocess_for_model(pil_image)
        t2 = time.time()
        probs_dict, explain_info = predict_and_explain(tensor, pil_resized)
        t3 = time.time()

        latency = {
            "preprocess_time_s": round(t2 - t1, 4),
            "inference_time_s": round(t3 - t2, 4),
            "total_time_s": round(t3 - t0, 4),
        }

        resp = {
            "filename": secure_filename(fs.filename),
            "probabilities": probs_dict,
            "chosen_explain": {
                "index": explain_info["chosen_index"],
                "label": explain_info["chosen_label"],
                "probability": float(explain_info["probability"]),
            },
            "latency": latency,
        }
        if include_overlay:
            import base64
            overlay_b64 = base64.b64encode(explain_info["overlay_png_bytes"]).decode("ascii")
            resp["overlay_base64_png"] = overlay_b64

        return jsonify(resp)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "Processing error: " + str(e)}), 500


if __name__ == "__main__":
    # ensure static/tmp exists
    os.makedirs(os.path.join(app.root_path, "static", "tmp"), exist_ok=True)
    app.run(host="0.0.0.0", port=5000, debug=True)
