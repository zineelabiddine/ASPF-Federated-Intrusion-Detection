# src/unsw_dp_tradeoff_experiments.py

import os
import math
import pandas as pd
import matplotlib.pyplot as plt

from src.unsw_aspf_experiments import run_single_aspf_experiment


def estimate_epsilon_gaussian(noise_multiplier, delta=1e-5):
    """
    Approximate epsilon for the Gaussian mechanism.

    epsilon ≈ sqrt(2 * ln(1.25 / delta)) / noise_multiplier

    This is a simplified estimate, not a full DP accountant.
    """

    if noise_multiplier <= 0:
        return float("inf")

    epsilon = math.sqrt(2 * math.log(1.25 / delta)) / noise_multiplier

    return epsilon


def simple_composition(epsilon_per_round, num_rounds):
    """
    Basic composition across communication rounds.

    total epsilon = num_rounds * epsilon_per_round
    """

    return num_rounds * epsilon_per_round


def run_dp_tradeoff_experiments():
    """
    Run privacy-utility tradeoff experiments using ASPF.

    We vary the DP Gaussian noise level and observe:
    - accuracy
    - F1-score
    - detection rate
    - false positive rate
    - approximate epsilon
    """

    clip_norm = 1.0
    delta = 1e-5
    num_rounds = 10

    dp_noise_values = [
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        1.00,
        2.00
    ]

    attack_type = "gaussian_noise"
    malicious_ratio = 0.4

    results = []

    for dp_noise_std in dp_noise_values:
        print(
            f"\nRunning DP tradeoff | "
            f"noise_std={dp_noise_std} | "
            f"attack={attack_type} | "
            f"malicious_ratio={malicious_ratio}"
        )

        experiment_result = run_single_aspf_experiment(
            malicious_ratio=malicious_ratio,
            attack_type=attack_type,
            use_dp=True,
            dp_noise_std=dp_noise_std,
            clip_norm=clip_norm,
            num_rounds=num_rounds,
            alpha=1.0
        )

        noise_multiplier = dp_noise_std / clip_norm

        epsilon_per_round = estimate_epsilon_gaussian(
            noise_multiplier=noise_multiplier,
            delta=delta
        )

        epsilon_total = simple_composition(
            epsilon_per_round=epsilon_per_round,
            num_rounds=num_rounds
        )

        results.append({
            "method": "ASPF + DP Tradeoff",
            "attack_type": attack_type,
            "malicious_ratio": malicious_ratio,
            "clip_norm": clip_norm,
            "dp_noise_std": dp_noise_std,
            "noise_multiplier": noise_multiplier,
            "delta": delta,
            "num_rounds": num_rounds,
            "epsilon_per_round_approx": epsilon_per_round,
            "epsilon_total_basic_composition": epsilon_total,
            "accuracy": experiment_result["accuracy"],
            "f1_score": experiment_result["f1_score"],
            "attacker_detection_rate": experiment_result["attacker_detection_rate"],
            "false_positive_rate": experiment_result["false_positive_rate"],
            "average_threshold": experiment_result["average_threshold"]
        })

    df = pd.DataFrame(results)

    output_table_dir = os.path.join("results", "tables")
    os.makedirs(output_table_dir, exist_ok=True)

    output_table_path = os.path.join(
        output_table_dir,
        "unsw_dp_tradeoff_results.csv"
    )

    df.to_csv(output_table_path, index=False)

    print("\nDP tradeoff results saved successfully!")
    print(f"File path: {output_table_path}")
    print(df.to_string(index=False))

    output_fig_dir = os.path.join("results", "figures")
    os.makedirs(output_fig_dir, exist_ok=True)

    # Graph 1: Accuracy vs DP noise
    plt.figure(figsize=(10, 6))
    plt.plot(
        df["dp_noise_std"],
        df["accuracy"],
        marker="o"
    )
    plt.title("Privacy–Utility Tradeoff: Accuracy vs DP Noise")
    plt.xlabel("DP Gaussian Noise Standard Deviation")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.tight_layout()

    accuracy_path = os.path.join(
        output_fig_dir,
        "dp_tradeoff_accuracy_vs_noise.png"
    )
    plt.savefig(accuracy_path)
    plt.close()

    # Graph 2: F1-score vs DP noise
    plt.figure(figsize=(10, 6))
    plt.plot(
        df["dp_noise_std"],
        df["f1_score"],
        marker="o"
    )
    plt.title("Privacy–Utility Tradeoff: F1-score vs DP Noise")
    plt.xlabel("DP Gaussian Noise Standard Deviation")
    plt.ylabel("F1-score")
    plt.grid(True)
    plt.tight_layout()

    f1_path = os.path.join(
        output_fig_dir,
        "dp_tradeoff_f1_score_vs_noise.png"
    )
    plt.savefig(f1_path)
    plt.close()

    # Graph 3: Epsilon vs DP noise
    plt.figure(figsize=(10, 6))
    plt.plot(
        df["dp_noise_std"],
        df["epsilon_total_basic_composition"],
        marker="o"
    )
    plt.title("Approximate Total Epsilon vs DP Noise")
    plt.xlabel("DP Gaussian Noise Standard Deviation")
    plt.ylabel("Approximate Total Epsilon")
    plt.grid(True)
    plt.tight_layout()

    epsilon_path = os.path.join(
        output_fig_dir,
        "dp_tradeoff_epsilon_vs_noise.png"
    )
    plt.savefig(epsilon_path)
    plt.close()

    # Graph 4: Accuracy vs Epsilon
    plt.figure(figsize=(10, 6))
    plt.plot(
        df["epsilon_total_basic_composition"],
        df["accuracy"],
        marker="o"
    )
    plt.title("Privacy–Utility Tradeoff: Accuracy vs Approximate Epsilon")
    plt.xlabel("Approximate Total Epsilon")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.tight_layout()

    accuracy_epsilon_path = os.path.join(
        output_fig_dir,
        "dp_tradeoff_accuracy_vs_epsilon.png"
    )
    plt.savefig(accuracy_epsilon_path)
    plt.close()

    print("\nDP tradeoff graphs saved successfully!")
    print(f"Accuracy graph: {accuracy_path}")
    print(f"F1-score graph: {f1_path}")
    print(f"Epsilon graph: {epsilon_path}")
    print(f"Accuracy vs epsilon graph: {accuracy_epsilon_path}")


if __name__ == "__main__":
    run_dp_tradeoff_experiments()