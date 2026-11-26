# src/plot_convergence_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_convergence_results():
    input_path = os.path.join("results", "tables", "unsw_convergence_results.csv")

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "unsw_convergence_results.csv not found. "
            "Run python -m src.unsw_convergence_experiments first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    # Accuracy plot
    plt.figure(figsize=(10, 6))
    for method in df["method"].unique():
        method_df = df[df["method"] == method]
        plt.plot(method_df["round"], method_df["accuracy"], marker="o", label=method)

    plt.title("Convergence Analysis: Accuracy per Communication Round")
    plt.xlabel("Communication Round")
    plt.ylabel("Accuracy")
    plt.xticks(sorted(df["round"].unique()))
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    accuracy_path = os.path.join(output_dir, "convergence_accuracy.png")
    plt.savefig(accuracy_path)
    plt.close()

    # F1 plot
    plt.figure(figsize=(10, 6))
    for method in df["method"].unique():
        method_df = df[df["method"] == method]
        plt.plot(method_df["round"], method_df["f1_score"], marker="o", label=method)

    plt.title("Convergence Analysis: F1-score per Communication Round")
    plt.xlabel("Communication Round")
    plt.ylabel("F1-score")
    plt.xticks(sorted(df["round"].unique()))
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    f1_path = os.path.join(output_dir, "convergence_f1_score.png")
    plt.savefig(f1_path)
    plt.close()

    print("Convergence graphs saved successfully!")
    print(f"Accuracy graph: {accuracy_path}")
    print(f"F1-score graph: {f1_path}")


if __name__ == "__main__":
    plot_convergence_results()