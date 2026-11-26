# src/plot_all_detector_comparison.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_metric(df, attack_type, use_dp, metric, ylabel, output_dir):
    subset = df[
        (df["attack_type"] == attack_type) &
        (df["use_dp"] == use_dp)
    ].copy()

    if subset.empty:
        print(f"No data for {attack_type}, use_dp={use_dp}, metric={metric}")
        return

    plt.figure(figsize=(10, 6))

    for detector in subset["detector"].unique():
        detector_df = subset[subset["detector"] == detector].sort_values(
            "malicious_ratio"
        )

        plt.plot(
            detector_df["malicious_ratio"] * 100,
            detector_df[metric],
            marker="o",
            label=detector
        )

    dp_label = "with DP" if use_dp else "without DP"

    plt.title(f"{ylabel} Comparison - {attack_type} - {dp_label}")
    plt.xlabel("Malicious Clients (%)")
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    safe_attack = attack_type.replace(" ", "_")
    safe_dp = "with_dp" if use_dp else "without_dp"
    safe_metric = metric.replace(" ", "_")

    output_path = os.path.join(
        output_dir,
        f"all_detectors_{safe_metric}_{safe_attack}_{safe_dp}.png"
    )

    plt.savefig(output_path)
    plt.close()

    print(f"Saved: {output_path}")


def plot_all_detector_comparison():
    input_path = os.path.join(
        "results",
        "tables",
        "all_detector_comparison_results.csv"
    )

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "all_detector_comparison_results.csv not found. "
            "Run python -m src.compare_all_detectors first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    metrics = [
        ("accuracy", "Accuracy"),
        ("f1_score", "F1-score"),
        ("attacker_detection_rate", "Attacker Detection Rate"),
        ("false_positive_rate", "False Positive Rate")
    ]

    attack_types = df["attack_type"].unique()
    dp_options = sorted(df["use_dp"].unique())

    for attack_type in attack_types:
        for use_dp in dp_options:
            for metric, ylabel in metrics:
                if metric in df.columns:
                    plot_metric(
                        df=df,
                        attack_type=attack_type,
                        use_dp=use_dp,
                        metric=metric,
                        ylabel=ylabel,
                        output_dir=output_dir
                    )

    print("\nAll detector comparison graphs saved successfully!")


if __name__ == "__main__":
    plot_all_detector_comparison()