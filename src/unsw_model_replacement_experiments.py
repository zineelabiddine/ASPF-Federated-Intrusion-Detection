# src/unsw_model_replacement_experiments.py

import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.data_preprocessing import load_unsw_nb15_dataset, split_data_among_clients
from src.model import create_mlp
from src.attacks import label_flipping_attack, model_replacement_attack
from src.defense import detect_malicious_clients_aspf, filter_malicious_clients
from src.privacy import apply_differential_privacy
from src.robust_aggregation import median_aggregate, trimmed_mean_aggregate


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


def run_single_model_replacement_experiment(
    method_name,
    num_clients=10,
    malicious_ratio=0.4,
    num_rounds=10,
    local_epochs=1,
    batch_size=64,
    sample_size=20000,
    use_aspf=False,
    use_privacy=False,
    use_median=False,
    use_trimmed_mean=False,
    scale_factor=5.0,
    clip_norm=1.0,
    dp_noise_std=0.01,
    alpha=1.0
):
    """
    Run one experiment under model replacement attack.
    """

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

    global_model = create_mlp(
        input_dim=input_dim,
        num_classes=num_classes
    )

    global_weights = get_model_weights(global_model)

    total_true_detected = 0
    total_detected = 0
    total_real_malicious = 0
    total_false_positive = 0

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

            # Malicious client first trains with flipped labels
            # then scales the poisoned update.
            if is_malicious:
                train_y = label_flipping_attack(client_y)

            local_model.fit(
                client_X,
                train_y,
                epochs=local_epochs,
                batch_size=batch_size,
                verbose=0
            )

            local_weights = get_model_weights(local_model)

            if is_malicious:
                local_weights = model_replacement_attack(
                    local_weights=local_weights,
                    global_weights=global_weights,
                    scale_factor=scale_factor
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
                min_suspicious=num_malicious
            )

            real_malicious_set = set(malicious_client_ids)
            detected_set = set(suspicious_clients)

            true_detected = len(real_malicious_set.intersection(detected_set))
            false_positive = len(detected_set - real_malicious_set)

            total_true_detected += true_detected
            total_detected += len(detected_set)
            total_real_malicious += len(real_malicious_set)
            total_false_positive += false_positive

            clean_client_weights = filter_malicious_clients(
                client_weights,
                suspicious_clients
            )

            if len(clean_client_weights) == 0:
                clean_client_weights = client_weights

            global_weights = average_weights(clean_client_weights)

        elif use_median:
            global_weights = median_aggregate(client_weights)

        elif use_trimmed_mean:
            global_weights = trimmed_mean_aggregate(
                client_weights,
                trim_ratio=0.2
            )

        else:
            global_weights = average_weights(client_weights)

        set_model_weights(global_model, global_weights)

    y_pred_prob = global_model.predict(X_test, verbose=0)
    y_pred = y_pred_prob.argmax(axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    if use_aspf and total_real_malicious > 0:
        detection_rate = total_true_detected / total_real_malicious
    else:
        detection_rate = None

    if use_aspf and total_detected > 0:
        false_positive_rate = total_false_positive / total_detected
    else:
        false_positive_rate = None

    return {
        "method": method_name,
        "attack_type": "model_replacement",
        "num_clients": num_clients,
        "malicious_ratio": malicious_ratio,
        "num_malicious_clients": num_malicious,
        "scale_factor": scale_factor,
        "use_aspf": use_aspf,
        "use_privacy": use_privacy,
        "use_median": use_median,
        "use_trimmed_mean": use_trimmed_mean,
        "accuracy": accuracy,
        "f1_score": f1,
        "attacker_detection_rate": detection_rate,
        "false_positive_rate": false_positive_rate
    }


def run_model_replacement_experiments():
    results = []

    settings = [
        {
            "method_name": "FedAvg + Model Replacement",
            "use_aspf": False,
            "use_privacy": False,
            "use_median": False,
            "use_trimmed_mean": False
        },
        {
            "method_name": "Model Replacement + ASPF",
            "use_aspf": True,
            "use_privacy": False,
            "use_median": False,
            "use_trimmed_mean": False
        },
        {
            "method_name": "Model Replacement + ASPF + Privacy",
            "use_aspf": True,
            "use_privacy": True,
            "use_median": False,
            "use_trimmed_mean": False
        },
        {
            "method_name": "Model Replacement + Median",
            "use_aspf": False,
            "use_privacy": False,
            "use_median": True,
            "use_trimmed_mean": False
        },
        {
            "method_name": "Model Replacement + Trimmed Mean",
            "use_aspf": False,
            "use_privacy": False,
            "use_median": False,
            "use_trimmed_mean": True
        }
    ]

    for setting in settings:
        print(f"\nRunning: {setting['method_name']}")

        result = run_single_model_replacement_experiment(
            method_name=setting["method_name"],
            use_aspf=setting["use_aspf"],
            use_privacy=setting["use_privacy"],
            use_median=setting["use_median"],
            use_trimmed_mean=setting["use_trimmed_mean"],
            scale_factor=5.0
        )

        results.append(result)

    df = pd.DataFrame(results)

    output_dir = os.path.join("results", "tables")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "unsw_model_replacement_results.csv")
    df.to_csv(output_path, index=False)

    print("\nModel replacement experiments saved successfully!")
    print(f"File path: {output_path}")
    print(df.to_string())


if __name__ == "__main__":
    run_model_replacement_experiments()