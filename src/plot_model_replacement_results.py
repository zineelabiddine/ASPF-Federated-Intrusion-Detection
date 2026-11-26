# src/plot_model_replacement_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_model_replacement_results():
    input_path = os.path.join(
        "results",
        "tables",
        "unsw_model_replacement_results.csv"
    )

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "unsw_model_replacement_results.csv not found. "
            "Run python -m src.unsw_model_replacement_experiments first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    # Accuracy graph
    plt.figure(figsize=(11, 6))
    plt.bar(df["method"], df["accuracy"])
    plt.title("Model Replacement Attack: Accuracy Comparison")
    plt.xlabel("Method")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0.0, 1.0)
    plt.grid(axis="y")
    plt.tight_layout()

    accuracy_path = os.path.join(
        output_dir,
        "model_replacement_accuracy_comparison.png"
    )

    plt.savefig(accuracy_path)
    plt.close()

    # F1-score graph
    plt.figure(figsize=(11, 6))
    plt.bar(df["method"], df["f1_score"])
    plt.title("Model Replacement Attack: F1-score Comparison")
    plt.xlabel("Method")
    plt.ylabel("F1-score")
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0.0, 1.0)
    plt.grid(axis="y")
    plt.tight_layout()

    f1_path = os.path.join(
        output_dir,
        "model_replacement_f1_score_comparison.png"
    )

    plt.savefig(f1_path)
    plt.close()

    print("Model replacement graphs saved successfully!")
    print(f"Accuracy graph: {accuracy_path}")
    print(f"F1-score graph: {f1_path}")


if __name__ == "__main__":
    plot_model_replacement_results()