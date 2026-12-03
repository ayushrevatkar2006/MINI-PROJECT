"""
gradcam.py
Generates a Grad-CAM heatmap for the predicted class using the last
convolutional layer of the model.

Steps:
  1. Build a sub-model that outputs both the last conv layer activations
     and the final prediction.
  2. Use tf.GradientTape to compute gradients of the class score
     w.r.t. the conv feature maps.
  3. Pool gradients over spatial dimensions -> channel weights.
  4. Weight feature maps by channel weights, ReLU, normalise.
  5. Resize to original image size and apply a colour map.
  6. Blend heatmap with the original image.
"""
import numpy as np
from PIL import Image

# cv2 and tensorflow are imported lazily inside functions
# so the app starts even if they are not yet installed


def _find_last_conv_layer(model) -> str:
    """
    Walk the model layers in reverse and return the name of the last
    Conv2D layer. Handles nested (Sequential / Functional) sub-models.
    """
    import tensorflow as tf
    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return layer.name + "/" + sub.name
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError(
        "No Conv2D layer found in the model. "
        "Cannot generate Grad-CAM heatmap."
    )


def _build_grad_model(model, last_conv_name: str):
    """
    Build a model that returns (conv_outputs, predictions) for a given input.
    Handles both flat and nested layer references.
    """
    import tensorflow as tf
    model_output = model.outputs[0] if model.outputs else model.output
    if "/" in last_conv_name:
        base_name, conv_name = last_conv_name.split("/", 1)
        base_layer = model.get_layer(base_name)
        conv_output = base_layer.get_layer(conv_name).output
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_output, model_output],
        )
    else:
        conv_output = model.get_layer(last_conv_name).output
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[conv_output, model_output],
        )
    return grad_model


def generate_gradcam(
    model,
    preprocessed_array: np.ndarray,
    class_index: int,
    original_image_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate Grad-CAM visualisations.

    Parameters
    ----------
    model               : loaded Keras model
    preprocessed_array  : np.ndarray  shape (1, 224, 224, 3)
    class_index         : int         index of the predicted class
    original_image_path : str         path to the original uploaded image

    Returns
    -------
    heatmap_rgb   : np.ndarray  uint8 coloured heatmap (H, W, 3)
    overlay_rgb   : np.ndarray  uint8 original image + heatmap overlay (H, W, 3)
    orig_rgb      : np.ndarray  uint8 original image (H, W, 3)
    """
    import cv2
    import tensorflow as tf

    # ── 1. Find last conv layer ──────────────────────────────────────────────
    last_conv_name = _find_last_conv_layer(model)

    # ── 2. Record gradients with GradientTape ───────────────────────────────
    input_tensor = tf.cast(preprocessed_array, tf.float32)

    if "/" not in last_conv_name and isinstance(model, tf.keras.Sequential):
        # Walk Sequential layers directly so Keras 3 never disconnects tensors
        with tf.GradientTape() as tape:
            x = input_tensor
            conv_outputs = None
            for layer in model.layers:
                x = layer(x, training=False)
                if layer.name == last_conv_name:
                    conv_outputs = x
            predictions = x
            class_score = predictions[:, class_index]
        grads = tape.gradient(class_score, conv_outputs)
    else:
        grad_model = _build_grad_model(model, last_conv_name)
        with tf.GradientTape() as tape:
            tape.watch(input_tensor)
            conv_outputs, predictions = grad_model(input_tensor)
            class_score = predictions[:, class_index]
        grads = tape.gradient(class_score, conv_outputs)   # (1, h, w, C)

    if grads is None:
        raise ValueError(
            f"Could not compute gradients for layer '{last_conv_name}'."
        )

    # ── 3. Pool gradients over spatial dimensions -> channel weights ─────────
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))  # (C,)

    # ── 4. Weight feature maps and apply ReLU ────────────────────────────────
    conv_outputs = conv_outputs[0]                        # (h, w, C)
    heatmap      = conv_outputs @ pooled_grads[..., tf.newaxis]  # (h, w, 1)
    heatmap      = tf.squeeze(heatmap)                    # (h, w)
    heatmap      = tf.nn.relu(heatmap).numpy()            # keep positives only

    # ── 5. Normalise safely ──────────────────────────────────────────────────
    h_max = heatmap.max()
    if h_max > 0:
        heatmap = heatmap / h_max

    # ── 6. Load original image for sizing ───────────────────────────────────
    orig_img = Image.open(original_image_path).convert("RGB")
    orig_rgb = np.array(orig_img, dtype=np.uint8)
    H, W     = orig_rgb.shape[:2]

    # ── 7. Resize heatmap to original image size ─────────────────────────────
    heatmap_resized = cv2.resize(heatmap, (W, H))

    # ── 8. Apply colour map (COLORMAP_JET) ───────────────────────────────────
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_bgr   = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb   = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # ── 9. Blend with original image ─────────────────────────────────────────
    overlay_rgb = cv2.addWeighted(orig_rgb, 0.6, heatmap_rgb, 0.4, 0)

    return heatmap_rgb, overlay_rgb, orig_rgb
