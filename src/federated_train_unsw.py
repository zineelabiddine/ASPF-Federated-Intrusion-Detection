# src/federated_train_unsw.py

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.data_preprocessing import load_unsw_nb15_dataset, split_data_among_clients
from src.model import create_mlp


def get_model_weights(model):
    return model.get_weights()


def set_model_weights(model, weights):
    model.set_weights(weights)


def average_weights(client_weights):
    """
    FedAvg: average model weights from all clients.
    """
    avg_weights = []

    for weights_tuple in zip(*client_weights):
        avg_weights.append(np.mean(weights_tuple, axis=0))

    return avg_weights


def train_federated_unsw(
    num_clients=10,
    num_rounds=10,
    local_epochs=1,
    batch_size=64,
    sample_size=20000
):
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

    print("Creating global model...")
    global_model = create_mlp(
        input_dim=input_dim,
        num_classes=num_classes
    )

    global_weights = get_model_weights(global_model)

    print("\nStarting Federated Learning on UNSW-NB15...")

    for round_num in range(1, num_rounds + 1):
        print(f"\n--- Communication Round {round_num}/{num_rounds} ---")

        client_weights = []

        for client_id, (client_X, client_y) in enumerate(clients_data):
            print(f"Training client {client_id + 1}/{num_clients}")

            local_model = create_mlp(
                input_dim=input_dim,
                num_classes=num_classes
            )

            set_model_weights(local_model, global_weights)

            local_model.fit(
                client_X,
                client_y,
                epochs=local_epochs,
                batch_size=batch_size,
                verbose=0
            )

            client_weights.append(get_model_weights(local_model))

        global_weights = average_weights(client_weights)
        set_model_weights(global_model, global_weights)

        y_pred_prob = global_model.predict(X_test, verbose=0)
        y_pred = y_pred_prob.argmax(axis=1)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        print(f"Global Accuracy: {acc:.4f} | Global F1-score: {f1:.4f}")

    print("\nFinal Federated UNSW-NB15 Results")

    y_pred_prob = global_model.predict(X_test, verbose=0)
    y_pred = y_pred_prob.argmax(axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_federated_unsw(
        num_clients=10,
        num_rounds=10,
        local_epochs=1,
        batch_size=64,
        sample_size=20000
    )