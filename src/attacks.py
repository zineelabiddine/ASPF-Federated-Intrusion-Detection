# src/attacks.py

import numpy as np


def label_flipping_attack(y):
    """
    Binary label flipping attack.
    For class 0 -> 1
    For class 1 -> 0

    This simulates a malicious vehicle training on wrong labels.
    """
    y_poisoned = np.copy(y)
    y_poisoned = 1 - y_poisoned
    return y_poisoned


def add_gaussian_noise_to_weights(weights, noise_std=0.5):
    """
    Model poisoning attack.
    Adds Gaussian noise to model weights before sending them to server.
    """
    poisoned_weights = []

    for layer_weights in weights:
        noise = np.random.normal(
            loc=0.0,
            scale=noise_std,
            size=layer_weights.shape
        )
        poisoned_weights.append(layer_weights + noise)

    return poisoned_weights


def sign_flipping_attack(weights):
    """
    Model poisoning attack.
    Reverses the direction of model update.
    """
    poisoned_weights = []

    for layer_weights in weights:
        poisoned_weights.append(-1 * layer_weights)

    return poisoned_weights
def subtract_weights(local_weights, global_weights):
    """
    Compute update = local_weights - global_weights.
    """
    return [
        local - global_w
        for local, global_w in zip(local_weights, global_weights)
    ]


def add_weights(global_weights, update_weights):
    """
    Compute new_weights = global_weights + update_weights.
    """
    return [
        global_w + update
        for global_w, update in zip(global_weights, update_weights)
    ]


def model_replacement_attack(local_weights, global_weights, scale_factor=5.0):
    """
    Model Replacement Attack.

    The attacker scales its local update to increase its influence
    during FedAvg aggregation.

    Steps:
    1. Compute local update:
       update = local_weights - global_weights

    2. Scale the update:
       scaled_update = scale_factor * update

    3. Return poisoned weights:
       poisoned_weights = global_weights + scaled_update
    """

    local_update = subtract_weights(local_weights, global_weights)

    scaled_update = [
        scale_factor * update
        for update in local_update
    ]

    poisoned_weights = add_weights(global_weights, scaled_update)

    return poisoned_weights
def subtract_weights(local_weights, global_weights):
    """
    Compute update = local_weights - global_weights.
    """
    return [
        local - global_w
        for local, global_w in zip(local_weights, global_weights)
    ]


def add_weights(global_weights, update_weights):
    """
    Compute new_weights = global_weights + update_weights.
    """
    return [
        global_w + update
        for global_w, update in zip(global_weights, update_weights)
    ]


def model_replacement_attack(local_weights, global_weights, scale_factor=5.0):
    """
    Model Replacement Attack.

    The attacker scales its local update to increase its influence
    during FedAvg aggregation.

    Steps:
    1. Compute local update:
       update = local_weights - global_weights

    2. Scale the update:
       scaled_update = scale_factor * update

    3. Return poisoned weights:
       poisoned_weights = global_weights + scaled_update
    """

    local_update = subtract_weights(local_weights, global_weights)

    scaled_update = [
        scale_factor * update
        for update in local_update
    ]

    poisoned_weights = add_weights(global_weights, scaled_update)

    return poisoned_weights