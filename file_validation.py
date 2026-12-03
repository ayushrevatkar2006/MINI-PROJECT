"""
file_validation.py
Validates uploaded files: extension check, content-based image verification,
size enforcement.
"""
import os
from PIL import Image
import io

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


def allowed_extension(filename: str) -> bool:
    """Return True only if the filename has an allowed extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_upload(file_storage) -> tuple[bool, str]:
    """
    Validate a Flask FileStorage object.
    Returns (is_valid: bool, error_message: str).
    error_message is empty string on success.
    """
    if file_storage is None or file_storage.filename == "":
        return False, "No file selected. Please choose an image."

    if not allowed_extension(file_storage.filename):
        return False, (
            f"Unsupported file type. Please upload a JPG or PNG image."
        )

    # Read bytes to check size and content
    file_bytes = file_storage.read()
    file_storage.seek(0)  # reset so Flask can still save it

    if len(file_bytes) == 0:
        return False, "The uploaded file is empty."

    if len(file_bytes) > MAX_FILE_BYTES:
        mb = len(file_bytes) / (1024 * 1024)
        return False, f"File is too large ({mb:.1f} MB). Maximum allowed is 10 MB."

    # Verify it can actually be decoded as an image
    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()  # raises if not a valid image
    except Exception:
        return False, "The file could not be opened as an image. It may be corrupted or in an unsupported format."

    return True, ""
