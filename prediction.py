"""
prediction.py
Loads the trained Keras model once and runs inference.
Returns the predicted class name and per-class probabilities.
"""
import json
import os
import numpy as np

# tensorflow imported lazily inside _load_assets() so app starts without it

MODEL_PATH       = os.path.join("models", "pap_smear_cnn.keras")
CLASS_NAMES_PATH = os.path.join("models", "class_names.json")

_model       = None   # cached model (loaded once)
_class_names = None   # cached class names


def _load_assets():
    """Load model and class names on first call; cache for reuse."""
    global _model, _class_names

    if not os.path.exists(CLASS_NAMES_PATH):
        raise FileNotFoundError(
            f"Class names file not found: {CLASS_NAMES_PATH}"
        )
    with open(CLASS_NAMES_PATH, "r") as f:
        _class_names = json.load(f)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}. "
            "Train the model using the provided Colab notebook and place "
            "pap_smear_cnn.keras in the models/ folder."
        )

    import tensorflow as tf
    _model = tf.keras.models.load_model(MODEL_PATH)


def get_model():
    """Return the cached model, loading it if necessary."""
    if _model is None:
        _load_assets()
    return _model


def get_class_names():
    """Return the cached class name list, loading it if necessary."""
    if _class_names is None:
        _load_assets()
    return _class_names


def predict(preprocessed_array: "np.ndarray") -> dict:
    """
    Run inference on a preprocessed image array.

    Parameters
    ----------
    preprocessed_array : np.ndarray  shape (1, 224, 224, 3)

    Returns
    -------
    dict with keys:
        predicted_class  : str   e.g. "Parabasal"
        confidence       : float e.g. 0.9231  (probability of predicted class)
        probabilities    : list of (class_name, probability) tuples, sorted desc
    """
    model       = get_model()
    class_names = get_class_names()

    raw_output = model.predict(preprocessed_array, verbose=0)  # shape (1, N)
    scores     = raw_output[0].astype(np.float64)               # shape (N,)

    # Convert logits to probabilities if the final layer has no softmax activation
    if np.all(scores >= 0) and np.isclose(np.sum(scores), 1.0, atol=1e-3):
        probs = scores
    else:
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / np.sum(exp_scores)

    predicted_idx   = int(np.argmax(probs))
    predicted_class = class_names[predicted_idx]
    confidence      = float(probs[predicted_idx])

    # Build sorted probability list for display
    prob_pairs = sorted(
        zip(class_names, probs.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )

    return {
        "predicted_class": predicted_class,
        "confidence":      confidence,
        "probabilities":   prob_pairs,
    }
