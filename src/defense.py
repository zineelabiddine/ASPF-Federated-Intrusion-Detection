# src/defense.py

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.ensemble import IsolationForest


def flatten_weights(weights):
    """
    Convert model weights from a list of arrays into one long 1D vector.

    TensorFlow model.get_weights() returns a list like:
    [
        weight_matrix_layer1,
        bias_layer1,
        weight_matrix_layer2,
        bias_layer2,
        ...
    ]

    Each item has a different shape, so we must flatten each item first,
    then concatenate them.
    """
    flattened_parts = []

    for w in weights:
        arr = np.asarray(w, dtype=np.float32)
        flattened_parts.append(arr.ravel())

    return np.concatenate(flattened_parts, axis=0)


def detect_malicious_clients_cosine(client_weights, threshold=0.85):
    """
    Detect malicious clients using fixed cosine similarity threshold.

    Any client update with similarity lower than threshold is marked suspicious.
    """
    flattened = np.array([flatten_weights(w) for w in client_weights])

    average_update = np.mean(flattened, axis=0).reshape(1, -1)

    similarities = []

    for client_vector in flattened:
        client_vector = client_vector.reshape(1, -1)
        sim = cosine_similarity(client_vector, average_update)[0][0]
        similarities.append(sim)

    similarities = np.array(similarities)

    suspicious_clients = []

    for idx, sim in enumerate(similarities):
        if sim < threshold:
            suspicious_clients.append(idx)

    return suspicious_clients, similarities


def detect_malicious_clients_lowest_similarity(client_weights, num_suspicious=1):
    """
    Detect malicious clients using the lowest cosine similarity.

    This method selects the clients whose updates are most different
    from the average update.
    """
    flattened = np.array([flatten_weights(w) for w in client_weights])

    average_update = np.mean(flattened, axis=0).reshape(1, -1)

    similarities = []

    for client_vector in flattened:
        client_vector = client_vector.reshape(1, -1)
        sim = cosine_similarity(client_vector, average_update)[0][0]
        similarities.append(sim)

    similarities = np.array(similarities)

    suspicious_clients = np.argsort(similarities)[:num_suspicious].tolist()

    return suspicious_clients, similarities


def filter_malicious_clients(client_weights, suspicious_clients):
    """
    Remove suspicious client weights before FedAvg aggregation.
    """
    clean_weights = []

    for idx, weights in enumerate(client_weights):
        if idx not in suspicious_clients:
            clean_weights.append(weights)

    return clean_weights


def extract_update_features(client_weights):
    """
    Extract statistical features from each client's model weights.

    These features are used by Isolation Forest:
    - mean
    - standard deviation
    - minimum
    - maximum
    - L2 norm
    """
    features = []

    for weights in client_weights:
        flat = flatten_weights(weights)

        feature_vector = [
            np.mean(flat),
            np.std(flat),
            np.min(flat),
            np.max(flat),
            np.linalg.norm(flat)
        ]

        features.append(feature_vector)

    return np.array(features, dtype=np.float32)


def detect_malicious_clients_isolation_forest(
    client_weights,
    contamination=0.2,
    random_state=42
):
    """
    Detect malicious clients using Isolation Forest.

    contamination means expected malicious ratio:
    - 0.1 = 10%
    - 0.2 = 20%
    - 0.4 = 40%

    Returns:
    - suspicious_clients: list of detected malicious client indexes
    - features: extracted statistical features
    """
    features = extract_update_features(client_weights)

    detector = IsolationForest(
        contamination=contamination,
        random_state=random_state
    )

    predictions = detector.fit_predict(features)

    suspicious_clients = []

    for idx, pred in enumerate(predictions):
        if pred == -1:
            suspicious_clients.append(idx)

    return suspicious_clients, features
def detect_malicious_clients_aspf(
    client_weights,
    alpha=1.0,
    min_suspicious=1
):
    """
    ASPF: Adaptive Similarity-Based Poisoning Filter.

    This method computes a poisoning score for each client:

        score = 1 - cosine_similarity(client_update, average_update)

    Then it uses an adaptive threshold:

        threshold = mean(scores) + alpha * std(scores)

    Clients with scores above the threshold are detected as suspicious.

    Parameters:
    - client_weights: list of client model weights
    - alpha: controls detection sensitivity
    - min_suspicious: minimum number of suspicious clients to return

    Returns:
    - suspicious_clients: detected suspicious client indexes
    - scores: poisoning scores for all clients
    - similarities: cosine similarities for all clients
    - threshold: adaptive threshold value
    """

    flattened = np.array([flatten_weights(w) for w in client_weights])

    average_update = np.mean(flattened, axis=0).reshape(1, -1)

    similarities = []

    for client_vector in flattened:
        client_vector = client_vector.reshape(1, -1)
        sim = cosine_similarity(client_vector, average_update)[0][0]
        similarities.append(sim)

    similarities = np.array(similarities)

    scores = 1.0 - similarities

    threshold = np.mean(scores) + alpha * np.std(scores)

    suspicious_clients = np.where(scores > threshold)[0].tolist()

    # Safety rule:
    # If adaptive threshold detects nobody, still select the highest-score clients.
    if len(suspicious_clients) < min_suspicious:
        suspicious_clients = np.argsort(scores)[-min_suspicious:].tolist()

    return suspicious_clients, scores, similarities, threshold