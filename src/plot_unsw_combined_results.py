# src/plot_unsw_combined_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_unsw_combined_results():
    input_path = os.path.join("results", "tables", "unsw_combined_attack_results.csv")

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "unsw_combined_attack_results.csv not found. "
            "Run python -m src.combine_unsw_results first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    for attack_type in df["attack_type"].unique():
        attack_df = df[df["attack_type"] == attack_type]

        # Accuracy graph
        plt.figure(figsize=(10, 6))

        for method in attack_df["method"].unique():
            method_df = attack_df[attack_df["method"] == method].sort_values(
                "malicious_ratio"
            )

            plt.plot(
                method_df["malicious_ratio"] * 100,
                method_df["accuracy"],
                marker="o",
                label=method
            )

        plt.title(f"UNSW-NB15 Accuracy Comparison - {attack_type}")
        plt.xlabel("Malicious Clients (%)")
        plt.ylabel("Accuracy")
        plt.ylim(0.70, 0.93)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        accuracy_path = os.path.join(
            output_dir,
            f"unsw_combined_accuracy_{attack_type}.png"
        )
        plt.savefig(accuracy_path)
        plt.close()

        # F1-score graph
        plt.figure(figsize=(10, 6))

        for method in attack_df["method"].unique():
            method_df = attack_df[attack_df["method"] == method].sort_values(
                "malicious_ratio"
            )

            plt.plot(
                method_df["malicious_ratio"] * 100,
                method_df["f1_score"],
                marker="o",
                label=method
            )

        plt.title(f"UNSW-NB15 F1-score Comparison - {attack_type}")
        plt.xlabel("Malicious Clients (%)")
        plt.ylabel("F1-score")
        plt.ylim(0.70, 0.93)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        f1_path = os.path.join(
            output_dir,
            f"unsw_combined_f1_score_{attack_type}.png"
        )
        plt.savefig(f1_path)
        plt.close()

        print(f"Saved graphs for {attack_type}:")
        print(f"  {accuracy_path}")
        print(f"  {f1_path}")


if __name__ == "__main__":
    plot_unsw_combined_results()