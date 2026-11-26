# src/final_results_summary.py

import os
import pandas as pd


def load_csv(path):
    if not os.path.exists(path):
        print(f"Warning: missing file: {path}")
        return None
    return pd.read_csv(path)


def final_results_summary():
    tables_dir = os.path.join("results", "tables")

    ablation_path = os.path.join(tables_dir, "unsw_ablation_study_results.csv")
    model_replacement_path = os.path.join(tables_dir, "unsw_model_replacement_results.csv")
    detector_path = os.path.join(tables_dir, "all_detector_comparison_results.csv")

    ablation_df = load_csv(ablation_path)
    model_df = load_csv(model_replacement_path)
    detector_df = load_csv(detector_path)

    rows = []

    if ablation_df is not None:
        for name in [
            "Clean FedAvg",
            "FedAvg + Attack",
            "Attack + ASPF",
            "Attack + ASPF + Privacy"
        ]:
            match = ablation_df[ablation_df["experiment"] == name]
            if not match.empty:
                r = match.iloc[0]
                rows.append({
                    "scenario": name,
                    "attack_type": r["attack_type"],
                    "method_category": "Ablation",
                    "accuracy": r["accuracy"],
                    "f1_score": r["f1_score"],
                    "attacker_detection_rate": r.get("attacker_detection_rate", None),
                    "false_positive_rate": r.get("false_positive_rate", None)
                })

    if model_df is not None:
        for name in [
            "FedAvg + Model Replacement",
            "Model Replacement + ASPF",
            "Model Replacement + ASPF + Privacy",
            "Model Replacement + Median",
            "Model Replacement + Trimmed Mean"
        ]:
            match = model_df[model_df["method"] == name]
            if not match.empty:
                r = match.iloc[0]
                rows.append({
                    "scenario": name,
                    "attack_type": r["attack_type"],
                    "method_category": "Model Replacement",
                    "accuracy": r["accuracy"],
                    "f1_score": r["f1_score"],
                    "attacker_detection_rate": r.get("attacker_detection_rate", None),
                    "false_positive_rate": r.get("false_positive_rate", None)
                })

    if detector_df is not None:
        # Best non-ASPF robust baseline under 40% Gaussian attack, no DP
        subset = detector_df[
            (detector_df["attack_type"] == "gaussian_noise") &
            (detector_df["malicious_ratio"] == 0.4) &
            (detector_df["use_dp"] == False) &
            (detector_df["detector"].isin([
                "Isolation Forest",
                "Krum",
                "Multi-Krum",
                "Median",
                "Trimmed Mean",
                "Lowest Cosine Similarity"
            ]))
        ]

        if not subset.empty:
            best = subset.sort_values("accuracy", ascending=False).iloc[0]
            rows.append({
                "scenario": "Best baseline under 40% Gaussian attack",
                "attack_type": best["attack_type"],
                "method_category": best["detector"],
                "accuracy": best["accuracy"],
                "f1_score": best["f1_score"],
                "attacker_detection_rate": best.get("attacker_detection_rate", None),
                "false_positive_rate": best.get("false_positive_rate", None)
            })

    summary_df = pd.DataFrame(rows)

    output_path = os.path.join(tables_dir, "final_results_summary.csv")
    summary_df.to_csv(output_path, index=False)

    print("Final results summary saved successfully!")
    print(f"File path: {output_path}")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    final_results_summary()