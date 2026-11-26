# src/combine_results.py

import os
import pandas as pd


def combine_results():
    label_path = os.path.join("results", "tables", "attack_ratio_results.csv")
    gaussian_path = os.path.join("results", "tables", "gaussian_attack_results.csv")

    if not os.path.exists(label_path):
        raise FileNotFoundError("attack_ratio_results.csv not found.")

    if not os.path.exists(gaussian_path):
        raise FileNotFoundError("gaussian_attack_results.csv not found.")

    label_df = pd.read_csv(label_path)
    gaussian_df = pd.read_csv(gaussian_path)

    label_df["attack_type"] = "label_flipping"

    # Keep same important columns
    wanted_columns = [
        "method",
        "attack_type",
        "num_clients",
        "malicious_ratio",
        "num_malicious_clients",
        "use_detection",
        "use_dp",
        "accuracy",
        "f1_score",
        "attacker_detection_rate",
        "false_positive_rate"
    ]

    label_df = label_df[wanted_columns]
    gaussian_df = gaussian_df[wanted_columns]

    combined_df = pd.concat([label_df, gaussian_df], ignore_index=True)

    output_dir = os.path.join("results", "tables")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "combined_attack_results.csv")
    combined_df.to_csv(output_path, index=False)

    print("Combined results saved successfully!")
    print(f"File path: {output_path}")
    print("\nCombined results:")
    print(combined_df.to_string())


if __name__ == "__main__":
    combine_results()