# src/compare_all_detectors.py

import os
import pandas as pd


def load_csv_if_exists(path):
    if os.path.exists(path):
        return pd.read_csv(path)

    print(f"Warning: file not found: {path}")
    return None


def standardize_columns(df, detector_name=None):
    if df is None:
        return None

    df = df.copy()

    if "detector" not in df.columns:
        df["detector"] = detector_name if detector_name else "Unknown"

    if detector_name is not None:
        df["detector"] = detector_name

    if "use_dp" not in df.columns:
        df["use_dp"] = False

    if "attack_type" not in df.columns:
        df["attack_type"] = "label_flip"

    if "alpha" not in df.columns:
        df["alpha"] = None

    if "average_threshold" not in df.columns:
        df["average_threshold"] = None

    if "attacker_detection_rate" not in df.columns:
        df["attacker_detection_rate"] = None

    if "false_positive_rate" not in df.columns:
        df["false_positive_rate"] = None

    if "malicious_selection_rate" not in df.columns:
        df["malicious_selection_rate"] = None

    if "trim_ratio" not in df.columns:
        df["trim_ratio"] = None

    return df


def extract_cosine_results():
    tables_dir = os.path.join("results", "tables")

    label_path = os.path.join(tables_dir, "unsw_attack_ratio_results.csv")
    gaussian_path = os.path.join(tables_dir, "unsw_gaussian_attack_results.csv")

    label_df = load_csv_if_exists(label_path)
    gaussian_df = load_csv_if_exists(gaussian_path)

    frames = []

    if label_df is not None:
        label_df = label_df.copy()
        label_df["attack_type"] = "label_flip"

        if "use_detection" in label_df.columns:
            label_df = label_df[label_df["use_detection"] == True]

        label_df["detector"] = "Lowest Cosine Similarity"
        frames.append(label_df)

    if gaussian_df is not None:
        gaussian_df = gaussian_df.copy()
        gaussian_df["attack_type"] = "gaussian_noise"

        if "use_detection" in gaussian_df.columns:
            gaussian_df = gaussian_df[gaussian_df["use_detection"] == True]

        gaussian_df["detector"] = "Lowest Cosine Similarity"
        frames.append(gaussian_df)

    if len(frames) == 0:
        return None

    return pd.concat(frames, ignore_index=True)


def load_krum_results():
    tables_dir = os.path.join("results", "tables")
    krum_path = os.path.join(tables_dir, "unsw_krum_results.csv")

    krum_df = load_csv_if_exists(krum_path)

    if krum_df is None:
        return None

    krum_df = krum_df.copy()

    krum_df["detector"] = krum_df["aggregation_method"].replace({
        "krum": "Krum",
        "multi_krum": "Multi-Krum"
    })

    krum_df["use_dp"] = False
    krum_df["attacker_detection_rate"] = None
    krum_df["false_positive_rate"] = None
    krum_df["alpha"] = None
    krum_df["average_threshold"] = None
    krum_df["trim_ratio"] = None

    return krum_df


def load_median_trimmed_results():
    tables_dir = os.path.join("results", "tables")
    path = os.path.join(tables_dir, "unsw_median_trimmed_results.csv")

    df = load_csv_if_exists(path)

    if df is None:
        return None

    df = df.copy()

    df["detector"] = df["aggregation_method"].replace({
        "median": "Median",
        "trimmed_mean": "Trimmed Mean"
    })

    df["use_dp"] = False
    df["attacker_detection_rate"] = None
    df["false_positive_rate"] = None
    df["malicious_selection_rate"] = None
    df["alpha"] = None
    df["average_threshold"] = None

    return df


def compare_all_detectors():
    tables_dir = os.path.join("results", "tables")
    os.makedirs(tables_dir, exist_ok=True)

    aspf_path = os.path.join(tables_dir, "unsw_aspf_results.csv")
    iso_path = os.path.join(tables_dir, "unsw_isolation_forest_results.csv")

    aspf_df = load_csv_if_exists(aspf_path)
    iso_df = load_csv_if_exists(iso_path)
    cosine_df = extract_cosine_results()
    krum_df = load_krum_results()
    median_trimmed_df = load_median_trimmed_results()

    aspf_df = standardize_columns(aspf_df, detector_name="ASPF")
    iso_df = standardize_columns(iso_df, detector_name="Isolation Forest")
    cosine_df = standardize_columns(cosine_df, detector_name="Lowest Cosine Similarity")
    krum_df = standardize_columns(krum_df)
    median_trimmed_df = standardize_columns(median_trimmed_df)

    frames = []

    for df in [cosine_df, iso_df, aspf_df, krum_df, median_trimmed_df]:
        if df is not None:
            frames.append(df)

    if len(frames) == 0:
        raise FileNotFoundError("No detector result files found.")

    combined_df = pd.concat(frames, ignore_index=True)

    wanted_columns = [
        "method",
        "detector",
        "attack_type",
        "num_clients",
        "malicious_ratio",
        "num_malicious_clients",
        "use_dp",
        "alpha",
        "trim_ratio",
        "accuracy",
        "f1_score",
        "attacker_detection_rate",
        "false_positive_rate",
        "malicious_selection_rate",
        "average_threshold"
    ]

    existing_columns = [col for col in wanted_columns if col in combined_df.columns]
    combined_df = combined_df[existing_columns]

    combined_df = combined_df.sort_values(
        by=["attack_type", "malicious_ratio", "use_dp", "detector"],
        ascending=[True, True, True, True]
    )

    output_path = os.path.join(tables_dir, "all_detector_comparison_results.csv")
    combined_df.to_csv(output_path, index=False)

    print("All detector comparison table saved successfully!")
    print(f"File path: {output_path}")
    print(combined_df.to_string())


if __name__ == "__main__":
    compare_all_detectors()