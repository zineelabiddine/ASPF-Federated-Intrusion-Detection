# src/plot_attack_ratio_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_attack_ratio_results():
    input_path = os.path.join("results", "tables", "attack_ratio_results.csv")

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "attack_ratio_results.csv not found. Run python -m src.attack_ratio_experiments first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    ratios = sorted(df["malicious_ratio"].unique())

    # Accuracy vs attack ratio
    plt.figure(figsize=(10, 6))

    for method in df["method"].unique():
        method_df = df[df["method"] == method].sort_values("malicious_ratio")
        plt.plot(
            method_df["malicious_ratio"] * 100,
            method_df["accuracy"],
            marker="o",
            label=method
        )

    plt.title("Accuracy Under Different Malicious Client Ratios")
    plt.xlabel("Malicious Clients (%)")
    plt.ylabel("Accuracy")
    plt.ylim(0.5, 1.0)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    accuracy_path = os.path.join(output_dir, "attack_ratio_accuracy.png")
    plt.savefig(accuracy_path)
    plt.close()

    # F1-score vs attack ratio
    plt.figure(figsize=(10, 6))

    for method in df["method"].unique():
        method_df = df[df["method"] == method].sort_values("malicious_ratio")
        plt.plot(
            method_df["malicious_ratio"] * 100,
            method_df["f1_score"],
            marker="o",
            label=method
        )

    plt.title("F1-score Under Different Malicious Client Ratios")
    plt.xlabel("Malicious Clients (%)")
    plt.ylabel("F1-score")
    plt.ylim(0.5, 1.0)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    f1_path = os.path.join(output_dir, "attack_ratio_f1_score.png")
    plt.savefig(f1_path)
    plt.close()

    # Detection rate
    detection_df = df[df["attacker_detection_rate"].notna()]

    plt.figure(figsize=(10, 6))

    for method in detection_df["method"].unique():
        method_df = detection_df[detection_df["method"] == method].sort_values("malicious_ratio")
        plt.plot(
            method_df["malicious_ratio"] * 100,
            method_df["attacker_detection_rate"],
            marker="o",
            label=method
        )

    plt.title("Attacker Detection Rate Under Different Malicious Client Ratios")
    plt.xlabel("Malicious Clients (%)")
    plt.ylabel("Detection Rate")
    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    detection_path = os.path.join(output_dir, "attack_ratio_detection_rate.png")
    plt.savefig(detection_path)
    plt.close()

    print("Attack ratio graphs saved successfully!")
    print(f"Accuracy graph: {accuracy_path}")
    print(f"F1-score graph: {f1_path}")
    print(f"Detection graph: {detection_path}")


if __name__ == "__main__":
    plot_attack_ratio_results()