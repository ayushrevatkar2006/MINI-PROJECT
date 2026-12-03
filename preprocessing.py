"""
preprocessing.py
Applies the same image preprocessing used during CNN training:
  - Open and convert to RGB
  - Resize to model input size (180x180, matching mini_progect_1.ipynb)
  - Keep pixel values in [0, 255] float32 (the model's Rescaling(1./255) layer normalises them)
  - Add batch dimension -> shape (1, 180, 180, 3)
"""
import numpy as np
from PIL import Image

# Must match img_height, img_width used during training
INPUT_SIZE = (180, 180)


def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk, preprocess it, and return a NumPy array
    with shape (1, 180, 180, 3) and dtype float32, pixel values in [0, 255].

    Raises ValueError if the image cannot be processed.
    """
    try:
        img = Image.open(image_path)
        img = img.convert("RGB")                     # ensure 3 channels
        img = img.resize(INPUT_SIZE, Image.BILINEAR) # resize to model input
        arr = np.array(img, dtype=np.float32)        # HxWx3 in [0, 255]
        arr = np.expand_dims(arr, axis=0)            # add batch dim -> (1,H,W,3)
        return arr
    except Exception as e:
        raise ValueError(f"Image preprocessing failed: {e}") from e
