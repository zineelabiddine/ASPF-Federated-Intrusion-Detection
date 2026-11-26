# src/plot_detector_comparison.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_detector_comparison():
    input_path = os.path.join("results", "tables", "detector_comparison_results.csv")

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "detector_comparison_results.csv not found. "
            "Run python -m src.compare_detectors first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    for attack_type in df["attack_type"].unique():
        for use_dp in sorted(df["use_dp"].unique()):
            subset = df[
                (df["attack_type"] == attack_type)
                & (df["use_dp"] == use_dp)
            ]

            dp_label = "with_dp" if use_dp else "without_dp"

            # Accuracy comparison
            plt.figure(figsize=(10, 6))

            for detector in subset["detector"].unique():
                method_df = subset[subset["detector"] == detector].sort_values(
                    "malicious_ratio"
                )

                plt.plot(
                    method_df["malicious_ratio"] * 100,
                    method_df["accuracy"],
                    marker="o",
                    label=detector
                )

            plt.title(f"Detector Accuracy Comparison - {attack_type} - {dp_label}")
            plt.xlabel("Malicious Clients (%)")
            plt.ylabel("Accuracy")
            plt.ylim(0.75, 0.93)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()

            accuracy_path = os.path.join(
                output_dir,
                f"detector_accuracy_{attack_type}_{dp_label}.png"
            )
            plt.savefig(accuracy_path)
            plt.close()

            # Detection rate comparison
            plt.figure(figsize=(10, 6))

            for detector in subset["detector"].unique():
                method_df = subset[subset["detector"] == detector].sort_values(
                    "malicious_ratio"
                )

                plt.plot(
                    method_df["malicious_ratio"] * 100,
                    method_df["attacker_detection_rate"],
                    marker="o",
                    label=detector
                )

            plt.title(f"Detector Detection Rate Comparison - {attack_type} - {dp_label}")
            plt.xlabel("Malicious Clients (%)")
            plt.ylabel("Detection Rate")
            plt.ylim(0.0, 1.05)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()

            detection_path = os.path.join(
                output_dir,
                f"detector_detection_rate_{attack_type}_{dp_label}.png"
            )
            plt.savefig(detection_path)
            plt.close()

            print(f"Saved detector comparison graphs for {attack_type} - {dp_label}:")
            print(f"  {accuracy_path}")
            print(f"  {detection_path}")


if __name__ == "__main__":
    plot_detector_comparison()