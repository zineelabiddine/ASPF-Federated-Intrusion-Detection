# src/plot_ablation_study.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_ablation_study():
    input_path = os.path.join(
        "results",
        "tables",
        "unsw_ablation_study_results.csv"
    )

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "unsw_ablation_study_results.csv not found. "
            "Run python -m src.unsw_ablation_study first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    # Accuracy graph
    plt.figure(figsize=(11, 6))
    plt.bar(df["experiment"], df["accuracy"])
    plt.title("Ablation Study: Accuracy Comparison")
    plt.xlabel("Experiment Setting")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0.70, 0.93)
    plt.grid(axis="y")
    plt.tight_layout()

    accuracy_path = os.path.join(
        output_dir,
        "ablation_accuracy_comparison.png"
    )

    plt.savefig(accuracy_path)
    plt.close()

    # F1-score graph
    plt.figure(figsize=(11, 6))
    plt.bar(df["experiment"], df["f1_score"])
    plt.title("Ablation Study: F1-score Comparison")
    plt.xlabel("Experiment Setting")
    plt.ylabel("F1-score")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0.75, 0.93)
    plt.grid(axis="y")
    plt.tight_layout()

    f1_path = os.path.join(
        output_dir,
        "ablation_f1_score_comparison.png"
    )

    plt.savefig(f1_path)
    plt.close()

    print("Ablation graphs saved successfully!")
    print(f"Accuracy graph: {accuracy_path}")
    print(f"F1-score graph: {f1_path}")


if __name__ == "__main__":
    plot_ablation_study()