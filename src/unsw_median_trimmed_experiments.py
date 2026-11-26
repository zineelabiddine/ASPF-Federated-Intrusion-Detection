# src/unsw_median_trimmed_experiments.py

import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.data_preprocessing import load_unsw_nb15_dataset, split_data_among_clients
from src.model import create_mlp
from src.attacks import label_flipping_attack, add_gaussian_noise_to_weights
from src.robust_aggregation import median_aggregate, trimmed_mean_aggregate


def get_model_weights(model):
    return model.get_weights()


def set_model_weights(model, weights):
    model.set_weights(weights)


def run_single_median_trimmed_experiment(
    num_clients=10,
    malicious_ratio=0.2,
    num_rounds=10,
    local_epochs=1,
    batch_size=64,
    sample_size=20000,
    attack_type="label_flip",
    aggregation_method="median",
    attack_noise_std=0.5,
    trim_ratio=0.2
):
    """
    Run one UNSW-NB15 experiment using Median or Trimmed Mean aggregation.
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
                    noise_std=attack_noise_std
                )

            client_weights.append(local_weights)

        if aggregation_method == "median":
            global_weights = median_aggregate(client_weights)

        elif aggregation_method == "trimmed_mean":
            global_weights = trimmed_mean_aggregate(
                client_weights,
                trim_ratio=trim_ratio
            )

        else:
            raise ValueError(
                "aggregation_method must be 'median' or 'trimmed_mean'"
            )

        set_model_weights(global_model, global_weights)

    y_pred_prob = global_model.predict(X_test, verbose=0)
    y_pred = y_pred_prob.argmax(axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    return {
        "num_clients": num_clients,
        "malicious_ratio": malicious_ratio,
        "num_malicious_clients": num_malicious,
        "attack_type": attack_type,
        "aggregation_method": aggregation_method,
        "trim_ratio": trim_ratio if aggregation_method == "trimmed_mean" else None,
        "accuracy": accuracy,
        "f1_score": f1
    }


def run_median_trimmed_experiments():
    results = []

    attack_ratios = [0.1, 0.2, 0.4]
    attack_types = ["label_flip", "gaussian_noise"]
    aggregation_methods = ["median", "trimmed_mean"]

    for attack_type in attack_types:
        for ratio in attack_ratios:
            for aggregation_method in aggregation_methods:
                print(
                    f"\nRunning {aggregation_method.upper()} | "
                    f"Attack: {attack_type} | "
                    f"Ratio: {int(ratio * 100)}%"
                )

                results.append(
                    {
                        "method": f"UNSW {attack_type} + {aggregation_method}",
                        **run_single_median_trimmed_experiment(
                            malicious_ratio=ratio,
                            attack_type=attack_type,
                            aggregation_method=aggregation_method
                        )
                    }
                )

    df = pd.DataFrame(results)

    output_dir = os.path.join("results", "tables")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "unsw_median_trimmed_results.csv")
    df.to_csv(output_path, index=False)

    print("\nMedian/Trimmed Mean experiments saved successfully!")
    print(f"File path: {output_path}")
    print(df.to_string())


if __name__ == "__main__":
    run_median_trimmed_experiments()