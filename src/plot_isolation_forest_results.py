# src/plot_isolation_forest_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt


def plot_isolation_forest_results():
    input_path = os.path.join("results", "tables", "unsw_isolation_forest_results.csv")

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            "unsw_isolation_forest_results.csv not found. "
            "Run python -m src.unsw_isolation_forest_experiments first."
        )

    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    for attack_type in df["attack_type"].unique():
        attack_df = df[df["attack_type"] == attack_type]

        # Accuracy graph
        plt.figure(figsize=(10, 6))

        for use_dp in attack_df["use_dp"].unique():
            method_df = attack_df[attack_df["use_dp"] == use_dp].sort_values(
                "malicious_ratio"
            )

            label = "Isolation Forest + DP" if use_dp else "Isolation Forest"

            plt.plot(
                method_df["malicious_ratio"] * 100,
                method_df["accuracy"],
                marker="o",
                label=label
            )

        plt.title(f"Isolation Forest Accuracy - {attack_type}")
        plt.xlabel("Malicious Clients (%)")
        plt.ylabel("Accuracy")
        plt.ylim(0.80, 0.93)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        accuracy_path = os.path.join(
            output_dir,
            f"isolation_forest_accuracy_{attack_type}.png"
        )
        plt.savefig(accuracy_path)
        plt.close()

        # Detection rate graph
        plt.figure(figsize=(10, 6))

        for use_dp in attack_df["use_dp"].unique():
            method_df = attack_df[attack_df["use_dp"] == use_dp].sort_values(
                "malicious_ratio"
            )

            label = "Isolation Forest + DP" if use_dp else "Isolation Forest"

            plt.plot(
                method_df["malicious_ratio"] * 100,
                method_df["attacker_detection_rate"],
                marker="o",
                label=label
            )

        plt.title(f"Isolation Forest Detection Rate - {attack_type}")
        plt.xlabel("Malicious Clients (%)")
        plt.ylabel("Detection Rate")
        plt.ylim(0.0, 1.05)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        detection_path = os.path.join(
            output_dir,
            f"isolation_forest_detection_rate_{attack_type}.png"
        )
        plt.savefig(detection_path)
        plt.close()

        print(f"Saved Isolation Forest graphs for {attack_type}:")
        print(f"  {accuracy_path}")
        print(f"  {detection_path}")


if __name__ == "__main__":
    plot_isolation_forest_results()
    # src/plot_isolation_forest_results.py

import os
import pandas as pd
import matplotlib.pyplot as plt

def plot_isolation_forest_results():
    input_path = os.path.join("results", "tables", "unsw_isolation_forest_results.csv")
    df = pd.read_csv(input_path)

    output_dir = os.path.join("results", "figures")
    os.makedirs(output_dir, exist_ok=True)

    # Plotting the results
    for attack_type in df["attack_type"].unique():
        attack_df = df[df["attack_type"] == attack_type]

        # Accuracy graph
        plt.figure(figsize=(10, 6))
        for use_dp in attack_df["use_dp"].unique():
            method_df = attack_df[attack_df["use_dp"] == use_dp].sort_values("malicious_ratio")
            label = "Isolation Forest + DP" if use_dp else "Isolation Forest"
            plt.plot(method_df["malicious_ratio"] * 100, method_df["accuracy"], marker="o", label=label)
        
        plt.title(f"Isolation Forest Accuracy - {attack_type}")
        plt.xlabel("Malicious Clients (%)")
        plt.ylabel("Accuracy")
        plt.ylim(0.80, 0.93)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        accuracy_path = os.path.join(output_dir, f"isolation_forest_accuracy_{attack_type}.png")
        plt.savefig(accuracy_path)
        plt.close()

        print(f"Saved Isolation Forest graphs for {attack_type}: {accuracy_path}")

if __name__ == "__main__":
    plot_isolation_forest_results()