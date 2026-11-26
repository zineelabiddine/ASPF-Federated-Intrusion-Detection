# src/results_summary.py

import os
import pandas as pd


def save_current_results():
    """
    Save the results we already got from the first experiments.
    """

    results = [
        {
            "method": "Centralized ML",
            "attack": "No",
            "defense": "No",
            "differential_privacy": "No",
            "accuracy": 0.9386,
            "f1_score": 0.9510,
            "attacker_detection_rate": None,
            "false_positive_rate": None
        },
        {
            "method": "FedAvg Clean",
            "attack": "No",
            "defense": "No",
            "differential_privacy": "No",
            "accuracy": 0.9649,
            "f1_score": 0.9722,
            "attacker_detection_rate": None,
            "false_positive_rate": None
        },
        {
            "method": "FedAvg + Poisoning Attack",
            "attack": "Label Flipping",
            "defense": "No",
            "differential_privacy": "No",
            "accuracy": 0.9211,
            "f1_score": 0.9362,
            "attacker_detection_rate": None,
            "false_positive_rate": None
        },
        {
            "method": "FedAvg + Attack + Detection",
            "attack": "Label Flipping",
            "defense": "Lowest Cosine Similarity",
            "differential_privacy": "No",
            "accuracy": 0.9649,
            "f1_score": 0.9722,
            "attacker_detection_rate": 1.0000,
            "false_positive_rate": 0.0000
        },
        {
            "method": "FedAvg + Attack + Detection + DP",
            "attack": "Label Flipping",
            "defense": "Lowest Cosine Similarity",
            "differential_privacy": "Yes",
            "accuracy": 0.9561,
            "f1_score": 0.9650,
            "attacker_detection_rate": 1.0000,
            "false_positive_rate": 0.0000
        }
    ]

    df = pd.DataFrame(results)

    output_dir = os.path.join("results", "tables")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "experiment_results.csv")
    df.to_csv(output_path, index=False)

    print("Results saved successfully!")
    print(f"File path: {output_path}")
    print("\nResults table:")
    print(df)


if __name__ == "__main__":
    save_current_results()