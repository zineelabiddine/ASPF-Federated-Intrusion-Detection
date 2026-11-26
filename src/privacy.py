# src/privacy.py

import numpy as np


def clip_weights_update(update_weights, clip_norm=1.0):
    """
    Clip the model update so it does not become too large.
    This helps limit information leakage and reduce attack impact.
    """

    flattened = np.concatenate([w.flatten() for w in update_weights])
    norm = np.linalg.norm(flattened)

    if norm > clip_norm:
        scale = clip_norm / norm
        clipped_update = [w * scale for w in update_weights]
    else:
        clipped_update = update_weights

    return clipped_update


def add_gaussian_noise(update_weights, noise_std=0.01):
    """
    Add Gaussian noise to simulate Differential Privacy.
    """

    noisy_update = []

    for w in update_weights:
        noise = np.random.normal(
            loc=0.0,
            scale=noise_std,
            size=w.shape
        )
        noisy_update.append(w + noise)

    return noisy_update


# src/privacy.py

import numpy as np


def apply_differential_privacy(weights, clip_norm=1.0, noise_std=0.01):
    """
    Apply simplified Differential Privacy to TensorFlow model updates.

    weights is a list of arrays:
    [
        layer1_weights,
        layer1_bias,
        layer2_weights,
        layer2_bias,
        ...
    ]

    We must process each array separately because every layer has a different shape.
    """

    private_weights = []

    for w in weights:
        arr = np.asarray(w, dtype=np.float32)

        # Clip values in this layer/update
        clipped = np.clip(arr, -clip_norm, clip_norm)

        # Add Gaussian noise with the same shape as this layer/update
        noise = np.random.normal(
            loc=0.0,
            scale=noise_std,
            size=clipped.shape
        ).astype(np.float32)

        private_layer = clipped + noise
        private_weights.append(private_layer)

    return private_weights