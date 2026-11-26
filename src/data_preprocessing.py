import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_test_dataset():
    data = load_breast_cancer()

    X = data.data
    y = data.target

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def split_data_among_clients(X, y, num_clients=10):
    client_data = []

    data_size = len(X)
    indices = np.arange(data_size)
    np.random.shuffle(indices)

    split_indices = np.array_split(indices, num_clients)

    for idx in split_indices:
        client_X = X[idx]
        client_y = y[idx]
        client_data.append((client_X, client_y))

    return client_data

def load_unsw_nb15_dataset(sample_size=20000):
    """
    Load UNSW-NB15 dataset for binary intrusion detection.

    Target:
    0 = normal
    1 = attack
    """

    import os
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    train_path = os.path.join("data", "raw", "UNSW_NB15_training-set.csv")
    test_path = os.path.join("data", "raw", "UNSW_NB15_testing-set.csv")

    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training file not found: {train_path}")

    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Testing file not found: {test_path}")

    print("Loading UNSW-NB15 dataset...")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Optional sampling to make first experiments faster
    if sample_size is not None:
        train_df = train_df.sample(
            n=min(sample_size, len(train_df)),
            random_state=42
        )

        test_df = test_df.sample(
            n=min(int(sample_size * 0.3), len(test_df)),
            random_state=42
        )

    # Target column
    y_train = train_df["label"].values
    y_test = test_df["label"].values

    # Drop columns that should not be used as features
    drop_cols = ["id", "label", "attack_cat"]

    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
    X_test = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])

    # Combine train and test before one-hot encoding to keep same columns
    combined = pd.concat([X_train, X_test], axis=0)

    # Convert categorical columns to numbers
    combined = pd.get_dummies(combined)

    # Split again
    X_train_encoded = combined.iloc[:len(X_train)]
    X_test_encoded = combined.iloc[len(X_train):]

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_encoded)
    X_test_scaled = scaler.transform(X_test_encoded)

    print("UNSW-NB15 loaded successfully!")
    print(f"Training shape: {X_train_scaled.shape}")
    print(f"Testing shape: {X_test_scaled.shape}")

    return X_train_scaled, X_test_scaled, y_train, y_test
# src/data_preprocessing.py

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Generate fake data representing network traffic for each car
def generate_fake_data(num_samples=200):
    X = np.random.rand(num_samples, 188)  # 188 features
    y = np.random.randint(0, 2, num_samples)  # 0 (normal) or 1 (attack)
    return X, y

# Split the data among multiple clients
def split_data_among_clients(X, y, num_clients=10):
    clients_data = []
    samples_per_client = len(X) // num_clients

    for i in range(num_clients):
        start = i * samples_per_client
        end = (i + 1) * samples_per_client
        X_client, y_client = X[start:end], y[start:end]
        clients_data.append((X_client, y_client))
    
    return clients_data