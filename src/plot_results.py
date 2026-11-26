# src/plot_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_results():
    input_path = os.path.join("results", "tables", "experiment_results.csv")

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "experiment_results.csv not found. Run python -m src.results_summary first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    # Short names for graph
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
    plt.title("Accuracy Comparison Across Experiments")
    plt.xlabel("Experiment")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=20)
    plt.tight_layout()
    accuracy_path = os.path.join(output_dir, "accuracy_comparison.png")
    plt.savefig(accuracy_path)
    plt.close()

    # F1-score graph
    plt.figure(figsize=(10, 5))
    plt.bar(short_names, df["f1_score"])
    plt.ylim(0.85, 1.0)
    plt.title("F1-score Comparison Across Experiments")
    plt.xlabel("Experiment")
    plt.ylabel("F1-score")
    plt.xticks(rotation=20)
    plt.tight_layout()
    f1_path = os.path.join(output_dir, "f1_score_comparison.png")
    plt.savefig(f1_path)
    plt.close()

    # Detection rate graph only for methods with defense
    defense_df = df[df["attacker_detection_rate"].notna()]

    plt.figure(figsize=(8, 5))
    plt.bar(
        ["Detection", "Detection+DP"],
        defense_df["attacker_detection_rate"]
    )
    plt.ylim(0, 1.1)
    plt.title("Attacker Detection Rate")
    plt.xlabel("Experiment")
    plt.ylabel("Detection Rate")
    plt.tight_layout()
    detection_path = os.path.join(output_dir, "attacker_detection_rate.png")
    plt.savefig(detection_path)
    plt.close()

    print("Graphs saved successfully!")
    print(f"Accuracy graph: {accuracy_path}")
    print(f"F1-score graph: {f1_path}")
    print(f"Detection graph: {detection_path}")


if __name__ == "__main__":
    plot_results()