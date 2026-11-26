# src/test_unsw_loader.py

from src.data_preprocessing import load_unsw_nb15_dataset


def test_loader():
    X_train, X_test, y_train, y_test = load_unsw_nb15_dataset(
        sample_size=20000
    )

    print("\nDataset test successful!")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    print("\nClass distribution in train:")
    print("Normal:", (y_train == 0).sum())
    print("Attack:", (y_train == 1).sum())

    print("\nClass distribution in test:")
    print("Normal:", (y_test == 0).sum())
    print("Attack:", (y_test == 1).sum())


if __name__ == "__main__":
    test_loader()