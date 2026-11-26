# src/efficiency_analysis.py

import os
import time
import numpy as np
import pandas as pd

from src.data_preprocessing import load_unsw_nb15_dataset, split_data_among_clients
from src.model import create_mlp
from src.defense import (
    detect_malicious_clients_aspf,
    detect_malicious_clients_isolation_forest,
    detect_malicious_clients_lowest_similarity
)
from src.robust_aggregation import (
    krum_aggregate,
    multi_krum_aggregate,
    median_aggregate,
    trimmed_mean_aggregate,
    flatten_weights
)


def get_model_size_bytes(weights):
    """
    Estimate model update size in bytes.
    """
    total_bytes = 0

    for w in weights:
        arr = np.asarray(w)
        total_bytes += arr.nbytes

    return total_bytes


def average_weights(client_weights):
    avg_weights = []

    for weights_tuple in zip(*client_weights):
        avg_weights.append(np.mean(weights_tuple, axis=0))

    return avg_weights


def create_dummy_client_updates(num_clients=10, sample_size=20000):
    """
    Create realistic client model updates by training each client for 1 epoch.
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

    global_model = create_mlp(
        input_dim=input_dim,
        num_classes=num_classes
    )

    global_weights = global_model.get_weights()

    client_weights = []

    for client_X, client_y in clients_data:
        local_model = create_mlp(
            input_dim=input_dim,
            num_classes=num_classes
        )

        local_model.set_weights(global_weights)

        local_model.fit(
            client_X,
            client_y,
            epochs=1,
            batch_size=64,
            verbose=0
        )

        client_weights.append(local_model.get_weights())

    return client_weights


def measure_runtime(method_name, function_call, repeats=5):
    """
    Measure average runtime of a function.
    """
    runtimes = []

    for _ in range(repeats):
        start = time.perf_counter()
        function_call()
        end = time.perf_counter()

        runtimes.append(end - start)

    return float(np.mean(runtimes)), float(np.std(runtimes))


def run_efficiency_analysis():
    num_clients = 10
    num_rounds = 10
    num_malicious = 2

    print("Creating dummy client updates...")
    client_weights = create_dummy_client_updates(
        num_clients=num_clients,
        sample_size=20000
    )

    one_update_bytes = get_model_size_bytes(client_weights[0])
    total_upload_per_round_bytes = one_update_bytes * num_clients
    total_upload_all_rounds_bytes = total_upload_per_round_bytes * num_rounds

    model_parameters = len(flatten_weights(client_weights[0]))

    print(f"Model parameters: {model_parameters}")
    print(f"One client update size: {one_update_bytes} bytes")

    results = []

    methods = [
        (
            "ASPF",
            lambda: detect_malicious_clients_aspf(
                client_weights,
                alpha=1.0,
                min_suspicious=num_malicious
            )
        ),
        (
            "Lowest Cosine Similarity",
            lambda: detect_malicious_clients_lowest_similarity(
                client_weights,
                num_suspicious=num_malicious
            )
        ),
        (
            "Isolation Forest",
            lambda: detect_malicious_clients_isolation_forest(
                client_weights,
                contamination=0.2
            )
        ),
        (
            "Krum",
            lambda: krum_aggregate(
                client_weights,
                num_malicious=num_malicious
            )
        ),
        (
            "Multi-Krum",
            lambda: multi_krum_aggregate(
                client_weights,
                num_malicious=num_malicious
            )
        ),
        (
            "Median",
            lambda: median_aggregate(client_weights)
        ),
        (
            "Trimmed Mean",
            lambda: trimmed_mean_aggregate(
                client_weights,
                trim_ratio=0.2
            )
        ),
        (
            "FedAvg",
            lambda: average_weights(client_weights)
        )
    ]

    for method_name, func in methods:
        print(f"Measuring {method_name}...")

        avg_runtime, std_runtime = measure_runtime(
            method_name=method_name,
            function_call=func,
            repeats=5
        )

        results.append({
            "method": method_name,
            "num_clients": num_clients,
            "num_rounds": num_rounds,
            "model_parameters": model_parameters,
            "one_update_bytes": one_update_bytes,
            "upload_per_round_bytes": total_upload_per_round_bytes,
            "upload_all_rounds_bytes": total_upload_all_rounds_bytes,
            "avg_runtime_seconds": avg_runtime,
            "std_runtime_seconds": std_runtime
        })

    df = pd.DataFrame(results)

    output_dir = os.path.join("results", "tables")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "efficiency_analysis.csv")
    df.to_csv(output_path, index=False)

    print("\nEfficiency analysis saved successfully!")
    print(f"File path: {output_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_efficiency_analysis()