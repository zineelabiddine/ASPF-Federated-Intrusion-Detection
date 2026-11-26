# src/federated_train_unsw_with_defense_dp.py

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.data_preprocessing import load_unsw_nb15_dataset, split_data_among_clients
from src.model import create_mlp
from src.attacks import label_flipping_attack, add_gaussian_noise_to_weights
from src.defense import detect_malicious_clients_lowest_similarity, filter_malicious_clients
from src.privacy import apply_differential_privacy


def get_model_weights(model):
    return model.get_weights()


def set_model_weights(model, weights):
    model.set_weights(weights)


def subtract_weights(local_weights, global_weights):
    """
    update = local weights - global weights
    """
    return [local - global_w for local, global_w in zip(local_weights, global_weights)]


def add_weights(global_weights, update_weights):
    """
    private local weights = global weights + private update
    """
    return [global_w + update for global_w, update in zip(global_weights, update_weights)]


def average_weights(client_weights):
    """
    FedAvg after removing suspicious clients.
    """
    avg_weights = []

    for weights_tuple in zip(*client_weights):
        avg_weights.append(np.mean(weights_tuple, axis=0))

    return avg_weights


def train_federated_unsw_with_defense_dp(
    num_clients=10,
    num_rounds=10,
    local_epochs=1,
    batch_size=64,
    sample_size=20000,
    malicious_client_ids=None,
    attack_type="label_flip",
    clip_norm=1.0,
    noise_std=0.01
):
    if malicious_client_ids is None:
        malicious_client_ids = [0, 1]

    print("Loading UNSW-NB15 dataset...")

    X_train, X_test, y_train, y_test = load_unsw_nb15_dataset(
        sample_size=sample_size
    )

    input_dim = X_train.shape[1]
    num_classes = len(set(y_train))

    print("Splitting UNSW-NB15 data among clients...")
    clients_data = split_data_among_clients(
        X_train,
        y_train,
        num_clients=num_clients
    )

    print(f"Malicious clients: {[i + 1 for i in malicious_client_ids]}")
    print(f"Attack type: {attack_type}")
    print(f"DP clip norm: {clip_norm}")
    print(f"DP noise std: {noise_std}")

    print("Creating global model...")
    global_model = create_mlp(
        input_dim=input_dim,
        num_classes=num_classes
    )

    global_weights = get_model_weights(global_model)

    total_true_malicious_detected = 0
    total_detected_as_malicious = 0
    total_real_malicious = 0
    total_false_positive = 0

    print("\nStarting Federated Learning on UNSW-NB15 WITH attack detection + DP...")

    for round_num in range(1, num_rounds + 1):
        print(f"\n--- Communication Round {round_num}/{num_rounds} ---")

        client_weights = []

        for client_id, (client_X, client_y) in enumerate(clients_data):
            is_malicious = client_id in malicious_client_ids

            if is_malicious:
                print(f"Training client {client_id + 1}/{num_clients}  <-- MALICIOUS")
            else:
                print(f"Training client {client_id + 1}/{num_clients}")

            local_model = create_mlp(
                input_dim=input_dim,
                num_classes=num_classes
            )

            set_model_weights(local_model, global_weights)

            train_y = client_y

            if is_malicious and attack_type == "label_flip":
                train_y = label_flipping_attack(client_y)

            local_model.fit(
                client_X,
                train_y,
                epochs=local_epochs,
                batch_size=batch_size,
                verbose=0
            )

            local_weights = get_model_weights(local_model)

            if is_malicious and attack_type == "gaussian_noise":
                local_weights = add_gaussian_noise_to_weights(
                    local_weights,
                    noise_std=0.5
                )

            # Convert local model weights to update
            local_update = subtract_weights(local_weights, global_weights)

            # Apply Differential Privacy to the update
            private_update = apply_differential_privacy(
                local_update,
                clip_norm=clip_norm,
                noise_std=noise_std
            )

            # Convert private update back to private local weights
            private_local_weights = add_weights(global_weights, private_update)

            client_weights.append(private_local_weights)

        suspicious_clients, similarities = detect_malicious_clients_lowest_similarity(
            client_weights,
            num_suspicious=len(malicious_client_ids)
        )

        print("Cosine similarities:")
        for i, sim in enumerate(similarities):
            print(f"Client {i + 1}: {sim:.4f}")

        print(f"Detected suspicious clients: {[i + 1 for i in suspicious_clients]}")

        real_malicious_set = set(malicious_client_ids)
        detected_set = set(suspicious_clients)

        true_detected = len(real_malicious_set.intersection(detected_set))
        false_positive = len(detected_set - real_malicious_set)

        total_true_malicious_detected += true_detected
        total_detected_as_malicious += len(detected_set)
        total_real_malicious += len(real_malicious_set)
        total_false_positive += false_positive

        clean_client_weights = filter_malicious_clients(
            client_weights,
            suspicious_clients
        )

        if len(clean_client_weights) == 0:
            print("Warning: all clients detected as malicious. Using all clients.")
            clean_client_weights = client_weights

        global_weights = average_weights(clean_client_weights)
        set_model_weights(global_model, global_weights)

        y_pred_prob = global_model.predict(X_test, verbose=0)
        y_pred = y_pred_prob.argmax(axis=1)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Global Accuracy: {acc:.4f} | Global F1-score: {f1:.4f}")

    print("\nFinal Federated UNSW-NB15 Results WITH Attack Detection + DP")

    y_pred_prob = global_model.predict(X_test, verbose=0)
    y_pred = y_pred_prob.argmax(axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    attacker_detection_rate = total_true_malicious_detected / total_real_malicious

    if total_detected_as_malicious > 0:
        false_positive_rate = total_false_positive / total_detected_as_malicious
    else:
        false_positive_rate = 0.0

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Attacker Detection Rate: {attacker_detection_rate:.4f}")
    print(f"False Positive Rate: {false_positive_rate:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_federated_unsw_with_defense_dp(
        num_clients=10,
        num_rounds=10,
        local_epochs=1,
        batch_size=64,
        sample_size=20000,
        malicious_client_ids=[0, 1],
        attack_type="label_flip",
        clip_norm=1.0,
        noise_std=0.01
    )