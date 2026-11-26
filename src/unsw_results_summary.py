# src/unsw_results_summary.py

import os
import pandas as pd


def save_unsw_results():
    results = [
        {
            "method": "Centralized MLP",
            "attack": "No",
            "defense": "No",
            "differential_privacy": "No",
            "accuracy": 0.9520,
            "f1_score": 0.9563,
            "attacker_detection_rate": None,
            "false_positive_rate": None
        },
        {
            "method": "Clean FedAvg",
            "attack": "No",
            "defense": "No",
            "differential_privacy": "No",
            "accuracy": 0.9037,
            "f1_score": 0.9116,
            "attacker_detection_rate": None,
            "false_positive_rate": None
        },
        {
            "method": "FedAvg + Label Flip Attack",
            "attack": "Label Flipping",
            "defense": "No",
            "differential_privacy": "No",
            "accuracy": 0.8983,
            "f1_score": 0.9053,
            "attacker_detection_rate": None,
            "false_positive_rate": None
        },
        {
            "method": "Attack + Detection",
            "attack": "Label Flipping",
            "defense": "Lowest Cosine Similarity",
            "differential_privacy": "No",
            "accuracy": 0.9047,
            "f1_score": 0.9120,
            "attacker_detection_rate": 1.0000,
            "false_positive_rate": 0.0000
        },
        {
            "method": "Attack + Detection + DP",
            "attack": "Label Flipping",
            "defense": "Lowest Cosine Similarity",
            "differential_privacy": "Yes",
            "accuracy": 0.9003,
            "f1_score": 0.9087,
            "attacker_detection_rate": 1.0000,
            "false_positive_rate": 0.0000
        }
    ]

    df = pd.DataFrame(results)

    output_dir = os.path.join("results", "tables")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "unsw_results.csv")
    df.to_csv(output_path, index=False)

    print("UNSW-NB15 results saved successfully!")
    print(f"File path: {output_path}")
    print("\nUNSW-NB15 results table:")
    print(df.to_string())


if __name__ == "__main__":
    save_unsw_results()