"""
test_preprocessing.py — TC-02 / TC-03 preprocessing unit tests.
"""
import os
import sys
import numpy as np
import pytest
from PIL import Image
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.preprocessing import preprocess_image, INPUT_SIZE


def _make_temp_image(mode="RGB", size=(300, 250), suffix=".jpg") -> str:
    img = Image.new(mode, size, color=(128, 64, 32))
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    img.save(tmp.name)
    tmp.close()
    return tmp.name


def test_preprocess_jpg():
    path = _make_temp_image(suffix=".jpg")
    arr  = preprocess_image(path)
    assert arr.shape == (1, INPUT_SIZE[1], INPUT_SIZE[0], 3)
    assert arr.dtype == np.float32
    assert arr.min() >= 0.0 and arr.max() <= 255.0
    os.unlink(path)


def test_preprocess_png():
    path = _make_temp_image(suffix=".png")
    arr  = preprocess_image(path)
    assert arr.shape == (1, INPUT_SIZE[1], INPUT_SIZE[0], 3)
    os.unlink(path)


def test_preprocess_rgba_converts_to_rgb():
    path = _make_temp_image(mode="RGBA", suffix=".png")
    arr  = preprocess_image(path)
    assert arr.shape[-1] == 3     # must be 3 channels
    os.unlink(path)


def test_preprocess_bad_path():
    with pytest.raises(ValueError):
        preprocess_image("/nonexistent/path/image.jpg")
