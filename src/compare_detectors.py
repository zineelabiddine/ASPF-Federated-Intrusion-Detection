# src/compare_detectors.py

import os
import pandas as pd


def normalize_attack_type(value):
    if value == "label_flip":
        return "label_flipping"
    return value


def compare_detectors():
    cosine_path = os.path.join("results", "tables", "unsw_combined_attack_results.csv")
    isolation_path = os.path.join("results", "tables", "unsw_isolation_forest_results.csv")

    if not os.path.exists(cosine_path):
        raise FileNotFoundError("unsw_combined_attack_results.csv not found.")

    if not os.path.exists(isolation_path):
        raise FileNotFoundError("unsw_isolation_forest_results.csv not found.")

    cosine_df = pd.read_csv(cosine_path)
    isolation_df = pd.read_csv(isolation_path)

    # Keep only rows with detection
    cosine_df = cosine_df[cosine_df["use_detection"] == True].copy()

    cosine_df["detector"] = "Lowest Cosine Similarity"

    cosine_keep = [
        "attack_type",
        "malicious_ratio",
        "num_malicious_clients",
        "detector",
        "use_dp",
        "accuracy",
        "f1_score",
        "attacker_detection_rate",
        "false_positive_rate"
    ]

    isolation_keep = [
        "attack_type",
        "malicious_ratio",
        "num_malicious_clients",
        "detector",
        "use_dp",
        "accuracy",
        "f1_score",
        "attacker_detection_rate",
        "false_positive_rate"
    ]

    cosine_df = cosine_df[cosine_keep]
    isolation_df = isolation_df[isolation_keep]

    isolation_df["attack_type"] = isolation_df["attack_type"].apply(
        normalize_attack_type
    )

    combined_df = pd.concat([cosine_df, isolation_df], ignore_index=True)

    combined_df = combined_df.sort_values(
        by=["attack_type", "malicious_ratio", "use_dp", "detector"]
    )

    output_dir = os.path.join("results", "tables")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "detector_comparison_results.csv")
    combined_df.to_csv(output_path, index=False)

    print("Detector comparison table saved successfully!")
    print(f"File path: {output_path}")
    print("\nDetector comparison:")
    print(combined_df.to_string())


if __name__ == "__main__":
    compare_detectors()
    # src/plot_detector_comparison.py

import os
import pandas as pd
import matplotlib.pyplot as plt

def plot_detector_comparison():
    input_path = os.path.join("results", "tables", "detector_comparison_results.csv")
    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    for attack_type in df["attack_type"].unique():
        for use_dp in sorted(df["use_dp"].unique()):
            subset = df[(df["attack_type"] == attack_type) & (df["use_dp"] == use_dp)]
            dp_label = "with_dp" if use_dp else "without_dp"

            # Accuracy comparison
            plt.figure(figsize=(10, 6))

            for detector in subset["detector"].unique():
                method_df = subset[subset["detector"] == detector].sort_values("malicious_ratio")
                plt.plot(method_df["malicious_ratio"] * 100, method_df["accuracy"], marker="o", label=detector)

            plt.title(f"Detector Accuracy Comparison - {attack_type} - {dp_label}")
            plt.xlabel("Malicious Clients (%)")
            plt.ylabel("Accuracy")
            plt.ylim(0.75, 0.93)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()

            accuracy_path = os.path.join(output_dir, f"detector_accuracy_{attack_type}_{dp_label}.png")
            plt.savefig(accuracy_path)
            plt.close()

            print(f"Saved detector comparison graphs for {attack_type} - {dp_label}: {accuracy_path}")

if __name__ == "__main__":
    plot_detector_comparison()