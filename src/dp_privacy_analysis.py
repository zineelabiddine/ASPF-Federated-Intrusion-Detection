# src/dp_privacy_analysis.py

import os
import math
import pandas as pd
import matplotlib.pyplot as plt


def estimate_epsilon_gaussian(noise_multiplier, delta=1e-5):
    """
    Approximate epsilon for the Gaussian mechanism.

    This uses the common simplified bound:

        epsilon ≈ sqrt(2 * ln(1.25 / delta)) / noise_multiplier

    where:
    - noise_multiplier = noise_std / clip_norm
    - delta is a small failure probability

    Important:
    This is a simplified privacy estimate, not a full moments accountant.
    """

    if noise_multiplier <= 0:
        return float("inf")

    epsilon = math.sqrt(2 * math.log(1.25 / delta)) / noise_multiplier

    return epsilon


def simple_composition(epsilon_per_round, num_rounds):
    """
    Basic composition:
    total epsilon = num_rounds * epsilon_per_round

    This is conservative and simple.
    """

    return num_rounds * epsilon_per_round


def run_dp_privacy_analysis():
    """
    Generate approximate privacy analysis for different DP noise levels.
    """

    clip_norm = 1.0
    delta = 1e-5
    num_rounds = 10

    noise_std_values = [
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        1.00,
        2.00
    ]

    results = []

    for noise_std in noise_std_values:
        noise_multiplier = noise_std / clip_norm

        epsilon_per_round = estimate_epsilon_gaussian(
            noise_multiplier=noise_multiplier,
            delta=delta
        )

        total_epsilon = simple_composition(
            epsilon_per_round=epsilon_per_round,
            num_rounds=num_rounds
        )

        results.append({
            "clip_norm": clip_norm,
            "noise_std": noise_std,
            "noise_multiplier": noise_multiplier,
            "delta": delta,
            "num_rounds": num_rounds,
            "epsilon_per_round_approx": epsilon_per_round,
            "epsilon_total_basic_composition": total_epsilon
        })

    df = pd.DataFrame(results)

    output_table_dir = os.path.join("results", "tables")
    os.makedirs(output_table_dir, exist_ok=True)

    output_table_path = os.path.join(
        output_table_dir,
        "dp_privacy_analysis.csv"
    )

    df.to_csv(output_table_path, index=False)

    print("DP privacy analysis saved successfully!")
    print(f"File path: {output_table_path}")
    print(df.to_string(index=False))

    output_fig_dir = os.path.join("results", "figures")
    os.makedirs(output_fig_dir, exist_ok=True)

    plt.figure(figsize=(10, 6))
    plt.plot(
        df["noise_std"],
        df["epsilon_total_basic_composition"],
        marker="o"
    )

    plt.title("Approximate Privacy Budget vs Gaussian Noise")
    plt.xlabel("Gaussian Noise Standard Deviation")
    plt.ylabel("Approximate Total Epsilon")
    plt.grid(True)
    plt.tight_layout()

    output_fig_path = os.path.join(
        output_fig_dir,
        "dp_privacy_budget_vs_noise.png"
    )

    plt.savefig(output_fig_path)
    plt.close()

    print(f"Privacy graph saved: {output_fig_path}")


if __name__ == "__main__":
    run_dp_privacy_analysis()