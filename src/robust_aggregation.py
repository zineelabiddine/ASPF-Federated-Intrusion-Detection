# src/robust_aggregation.py

import numpy as np


def flatten_weights(weights):
    """
    Flatten TensorFlow model weights into one vector.
    """
    return np.concatenate([
        np.asarray(w, dtype=np.float32).ravel()
        for w in weights
    ])


def average_weights(client_weights):
    """
    Standard FedAvg aggregation.
    """
    avg_weights = []

    for weights_tuple in zip(*client_weights):
        avg_weights.append(np.mean(weights_tuple, axis=0))

    return avg_weights


def krum_aggregate(client_weights, num_malicious):
    """
    Krum robust aggregation.

    Krum selects one client update that is closest to most other updates.

    Parameters:
    - client_weights: list of model weights from clients
    - num_malicious: expected number of malicious clients

    Requirement:
    n > 2f + 2
    where:
    n = number of clients
    f = number of malicious clients
    """

    n = len(client_weights)
    f = num_malicious

    if n <= 2 * f + 2:
        print(
            f"Warning: Krum condition not satisfied: n={n}, f={f}. "
            f"Using FedAvg fallback."
        )
        return average_weights(client_weights), -1

    flattened = [flatten_weights(w) for w in client_weights]

    scores = []

    for i in range(n):
        distances = []

        for j in range(n):
            if i != j:
                distance = np.linalg.norm(flattened[i] - flattened[j]) ** 2
                distances.append(distance)

        distances = sorted(distances)

        # Krum score = sum of closest n - f - 2 distances
        closest_count = n - f - 2
        score = sum(distances[:closest_count])
        scores.append(score)

    selected_index = int(np.argmin(scores))

    return client_weights[selected_index], selected_index


def multi_krum_aggregate(client_weights, num_malicious, num_selected=None):
    """
    Multi-Krum robust aggregation.

    Selects multiple low-score client updates and averages them.
    """

    n = len(client_weights)
    f = num_malicious

    if n <= 2 * f + 2:
        print(
            f"Warning: Multi-Krum condition not satisfied: n={n}, f={f}. "
            f"Using FedAvg fallback."
        )
        return average_weights(client_weights), []

    if num_selected is None:
        num_selected = n - f - 2

    flattened = [flatten_weights(w) for w in client_weights]

    scores = []

    for i in range(n):
        distances = []

        for j in range(n):
            if i != j:
                distance = np.linalg.norm(flattened[i] - flattened[j]) ** 2
                distances.append(distance)

        distances = sorted(distances)
        closest_count = n - f - 2
        score = sum(distances[:closest_count])
        scores.append(score)

    selected_indices = np.argsort(scores)[:num_selected].tolist()
    selected_weights = [client_weights[i] for i in selected_indices]

    aggregated_weights = average_weights(selected_weights)

    return aggregated_weights, selected_indices
def median_aggregate(client_weights):
    """
    Coordinate-wise Median aggregation.

    For each model parameter, take the median value across clients.
    This is more robust than FedAvg when some clients send extreme values.
    """
    median_weights = []

    for weights_tuple in zip(*client_weights):
        stacked = np.stack(weights_tuple, axis=0)
        median_layer = np.median(stacked, axis=0)
        median_weights.append(median_layer)

    return median_weights


def trimmed_mean_aggregate(client_weights, trim_ratio=0.2):
    """
    Coordinate-wise Trimmed Mean aggregation.

    For each model parameter:
    - sort client values
    - remove lowest and highest trim_ratio values
    - average remaining values
    """
    n = len(client_weights)
    trim_count = int(n * trim_ratio)

    trimmed_weights = []

    for weights_tuple in zip(*client_weights):
        stacked = np.stack(weights_tuple, axis=0)
        sorted_values = np.sort(stacked, axis=0)

        if trim_count > 0 and (2 * trim_count) < n:
            trimmed = sorted_values[trim_count:n - trim_count]
        else:
            trimmed = sorted_values

        trimmed_layer = np.mean(trimmed, axis=0)
        trimmed_weights.append(trimmed_layer)

    return trimmed_weights