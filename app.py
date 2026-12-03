"""
app.py  –  Flask entry point for the Pap Smear XAI web application.

Routes:
    GET  /           Home page (upload form)
    POST /predict    Receives image, runs inference + Grad-CAM, shows results
    GET  /about      About page
    GET  /uploads/<filename>   Serve uploaded images
    GET  /outputs/<filename>   Serve generated heatmap / overlay images
"""
import os
import uuid
import json

import numpy as np
from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, send_from_directory,
)
from PIL import Image
from werkzeug.utils import secure_filename

from utils.file_validation import validate_upload
from utils.preprocessing   import preprocess_image
from utils.prediction      import predict, get_class_names
from utils.gradcam         import generate_gradcam

# ── App configuration ────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "pap-smear-xai-secret-key-2024"   # needed for flash messages

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
OUTPUT_FOLDER = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB hard limit


# ── Helper ───────────────────────────────────────────────────────────────────
def save_array_as_image(array: np.ndarray, folder: str, suffix: str) -> str:
    """Save a NumPy uint8 RGB array as PNG and return the filename."""
    filename = f"{uuid.uuid4().hex}_{suffix}.png"
    path     = os.path.join(folder, filename)
    img      = Image.fromarray(array.astype(np.uint8))
    img.save(path)
    return filename


# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/outputs/<filename>")
def output_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename)


@app.route("/predict", methods=["POST"])
def predict_route():
    # ── 1. Validate uploaded file ────────────────────────────────────────────
    file = request.files.get("image")
    is_valid, error_msg = validate_upload(file)
    if not is_valid:
        flash(error_msg, "error")
        return redirect(url_for("index"))

    # ── 2. Save upload with a safe generated filename ────────────────────────
    ext           = file.filename.rsplit(".", 1)[1].lower()
    safe_filename = f"{uuid.uuid4().hex}.{ext}"
    upload_path   = os.path.join(UPLOAD_FOLDER, safe_filename)
    file.save(upload_path)

    try:
        # ── 3. Preprocess ────────────────────────────────────────────────────
        preprocessed = preprocess_image(upload_path)

        # ── 4. Predict ───────────────────────────────────────────────────────
        result       = predict(preprocessed)
        class_names  = get_class_names()
        class_index  = class_names.index(result["predicted_class"])

        # ── 5. Grad-CAM ──────────────────────────────────────────────────────
        from utils.prediction import get_model
        model = get_model()
        heatmap_rgb, overlay_rgb, orig_rgb = generate_gradcam(
            model, preprocessed, class_index, upload_path
        )

        # ── 6. Save outputs ──────────────────────────────────────────────────
        heatmap_filename = save_array_as_image(heatmap_rgb, OUTPUT_FOLDER, "heatmap")
        overlay_filename = save_array_as_image(overlay_rgb, OUTPUT_FOLDER, "overlay")

        return render_template(
            "result.html",
            predicted_class = result["predicted_class"],
            confidence      = round(result["confidence"] * 100, 2),
            probabilities   = [(c, round(p * 100, 2)) for c, p in result["probabilities"]],
            original_url    = url_for("uploaded_file", filename=safe_filename),
            heatmap_url     = url_for("output_file",   filename=heatmap_filename),
            overlay_url     = url_for("output_file",   filename=overlay_filename),
        )

    except FileNotFoundError as e:
        # Model not placed yet – show friendly integration-pending page
        return render_template("error.html", error_type="model_missing",
                               message=str(e))

    except Exception as e:
        app.logger.exception("Prediction error")
        return render_template("error.html", error_type="runtime",
                               message="An unexpected error occurred during analysis.")


@app.errorhandler(413)
def file_too_large(e):
    flash("File is too large. Maximum allowed size is 10 MB.", "error")
    return redirect(url_for("index"))


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
