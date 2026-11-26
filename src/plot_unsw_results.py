# src/plot_unsw_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_unsw_results():
    input_path = os.path.join("results", "tables", "unsw_results.csv")

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "unsw_results.csv not found. Run python -m src.unsw_results_summary first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    short_names = [
        "Centralized",
        "FedAvg",
        "Attack",
        "Detection",
        "Detection+DP"
    ]

    # Accuracy graph
    plt.figure(figsize=(10, 5))
    plt.bar(short_names, df["accuracy"])
    plt.ylim(0.85, 1.0)
    plt.title("UNSW-NB15 Accuracy Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=20)
    plt.tight_layout()

    accuracy_path = os.path.join(output_dir, "unsw_accuracy_comparison.png")
    plt.savefig(accuracy_path)
    plt.close()

    # F1-score graph
    plt.figure(figsize=(10, 5))
    plt.bar(short_names, df["f1_score"])
    plt.ylim(0.85, 1.0)
    plt.title("UNSW-NB15 F1-score Comparison")
    plt.xlabel("Experiment")
    plt.ylabel("F1-score")
    plt.xticks(rotation=20)
    plt.tight_layout()

    f1_path = os.path.join(output_dir, "unsw_f1_score_comparison.png")
    plt.savefig(f1_path)
    plt.close()

    # Detection rate graph
    defense_df = df[df["attacker_detection_rate"].notna()]

    plt.figure(figsize=(8, 5))
    plt.bar(
        ["Detection", "Detection+DP"],
        defense_df["attacker_detection_rate"]
    )
    plt.ylim(0, 1.1)
    plt.title("UNSW-NB15 Attacker Detection Rate")
    plt.xlabel("Experiment")
    plt.ylabel("Detection Rate")
    plt.tight_layout()

    detection_path = os.path.join(output_dir, "unsw_detection_rate.png")
    plt.savefig(detection_path)
    plt.close()

    print("UNSW-NB15 graphs saved successfully!")
    print(f"Accuracy graph: {accuracy_path}")
    print(f"F1-score graph: {f1_path}")
    print(f"Detection graph: {detection_path}")


if __name__ == "__main__":
    plot_unsw_results()