# src/centralized_train_unsw.py

from sklearn.metrics import accuracy_score, f1_score, classification_report
from src.data_preprocessing import load_unsw_nb15_dataset
from src.model import create_mlp


def train_centralized_unsw():
    X_train, X_test, y_train, y_test = load_unsw_nb15_dataset(
        sample_size=20000
    )

    input_dim = X_train.shape[1]
    num_classes = len(set(y_train))

    model = create_mlp(
        input_dim=input_dim,
        num_classes=num_classes
    )

    print("Starting centralized training on UNSW-NB15...")

    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=64,
        validation_split=0.1,
        verbose=1
    )

    y_pred_prob = model.predict(X_test)
    y_pred = y_pred_prob.argmax(axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\nCentralized UNSW-NB15 Results")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_centralized_unsw()