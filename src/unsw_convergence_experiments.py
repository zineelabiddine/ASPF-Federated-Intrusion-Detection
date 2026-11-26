# src/unsw_convergence_experiments.py

import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.data_preprocessing import load_unsw_nb15_dataset, split_data_among_clients
from src.model import create_mlp
from src.attacks import label_flipping_attack, add_gaussian_noise_to_weights
from src.defense import detect_malicious_clients_aspf, filter_malicious_clients
from src.privacy import apply_differential_privacy
from src.robust_aggregation import median_aggregate


def get_model_weights(model):
    return model.get_weights()


def set_model_weights(model, weights):
    model.set_weights(weights)


def subtract_weights(local_weights, global_weights):
    return [
        local - global_w
        for local, global_w in zip(local_weights, global_weights)
    ]


def add_weights(global_weights, update_weights):
    return [
        global_w + update
        for global_w, update in zip(global_weights, update_weights)
    ]


def average_weights(client_weights):
    avg_weights = []

    for weights_tuple in zip(*client_weights):
        avg_weights.append(np.mean(weights_tuple, axis=0))

    return avg_weights


def evaluate_global_model(model, X_test, y_test):
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = y_pred_prob.argmax(axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    return accuracy, f1


def run_single_convergence_experiment(
    method_name,
    num_clients=10,
    malicious_ratio=0.4,
    num_rounds=10,
    local_epochs=1,
    batch_size=64,
    sample_size=20000,
    attack_type="gaussian_noise",
    use_attack=True,
    use_aspf=False,
    use_privacy=False,
    use_median=False,
    attack_noise_std=0.5,
    clip_norm=1.0,
    dp_noise_std=0.01,
    alpha=1.0
):
    X_train, X_test, y_train, y_test = load_unsw_nb15_dataset(
        sample_size=sample_size
    )

    input_dim = X_train.shape[1]
    num_classes = len(set(y_train))

    clients_data = split_data_among_clients(
        X_train,
        y_train,
        num_clients=num_clients
    )

    num_malicious = max(1, int(num_clients * malicious_ratio))
    malicious_client_ids = list(range(num_malicious))

    if not use_attack:
        malicious_client_ids = []
        num_malicious = 0

    global_model = create_mlp(
        input_dim=input_dim,
        num_classes=num_classes
    )

    global_weights = get_model_weights(global_model)

    round_results = []

    for round_num in range(1, num_rounds + 1):
        client_weights = []

        for client_id, (client_X, client_y) in enumerate(clients_data):
            is_malicious = client_id in malicious_client_ids

            local_model = create_mlp(
                input_dim=input_dim,
                num_classes=num_classes
            )

            set_model_weights(local_model, global_weights)

            train_y = client_y

            if use_attack and is_malicious and attack_type == "label_flip":
                train_y = label_flipping_attack(client_y)

            local_model.fit(
                client_X,
                train_y,
                epochs=local_epochs,
                batch_size=batch_size,
                verbose=0
            )

            local_weights = get_model_weights(local_model)

            if use_attack and is_malicious and attack_type == "gaussian_noise":
                local_weights = add_gaussian_noise_to_weights(
                    local_weights,
                    noise_std=attack_noise_std
                )

            if use_privacy:
                local_update = subtract_weights(local_weights, global_weights)

                private_update = apply_differential_privacy(
                    local_update,
                    clip_norm=clip_norm,
                    noise_std=dp_noise_std
                )

                local_weights = add_weights(global_weights, private_update)

            client_weights.append(local_weights)

        if use_aspf:
            suspicious_clients, scores, similarities, threshold = detect_malicious_clients_aspf(
                client_weights,
                alpha=alpha,
                min_suspicious=max(1, num_malicious) if num_malicious > 0 else 1
            )

            clean_client_weights = filter_malicious_clients(
                client_weights,
                suspicious_clients
            )

            if len(clean_client_weights) == 0:
                clean_client_weights = client_weights

            global_weights = average_weights(clean_client_weights)

        elif use_median:
            global_weights = median_aggregate(client_weights)

        else:
            global_weights = average_weights(client_weights)

        set_model_weights(global_model, global_weights)

        accuracy, f1 = evaluate_global_model(global_model, X_test, y_test)

        round_results.append({
            "method": method_name,
            "round": round_num,
            "accuracy": accuracy,
            "f1_score": f1
        })

        print(
            f"{method_name} | Round {round_num}/{num_rounds} | "
            f"Accuracy: {accuracy:.4f} | F1-score: {f1:.4f}"
        )

    return round_results


def run_convergence_experiments():
    all_results = []

    settings = [
        {
            "method_name": "Clean FedAvg",
            "use_attack": False,
            "use_aspf": False,
            "use_privacy": False,
            "use_median": False
        },
        {
            "method_name": "FedAvg + Attack",
            "use_attack": True,
            "use_aspf": False,
            "use_privacy": False,
            "use_median": False
        },
        {
            "method_name": "Attack + ASPF",
            "use_attack": True,
            "use_aspf": True,
            "use_privacy": False,
            "use_median": False
        },
        {
            "method_name": "Attack + ASPF + Privacy",
            "use_attack": True,
            "use_aspf": True,
            "use_privacy": True,
            "use_median": False
        },
        {
            "method_name": "Median Aggregation",
            "use_attack": True,
            "use_aspf": False,
            "use_privacy": False,
            "use_median": True
        }
    ]

    for setting in settings:
        print(f"\nRunning convergence experiment: {setting['method_name']}")

        results = run_single_convergence_experiment(
            method_name=setting["method_name"],
            use_attack=setting["use_attack"],
            use_aspf=setting["use_aspf"],
            use_privacy=setting["use_privacy"],
            use_median=setting["use_median"]
        )

        all_results.extend(results)

    df = pd.DataFrame(all_results)

    output_dir = os.path.join("results", "tables")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "unsw_convergence_results.csv")
    df.to_csv(output_path, index=False)

    print("\nConvergence results saved successfully!")
    print(f"File path: {output_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_convergence_experiments()