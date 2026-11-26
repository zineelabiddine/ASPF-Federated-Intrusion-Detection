from sklearn.metrics import accuracy_score, f1_score, classification_report
from src.data_preprocessing import load_test_dataset
from src.model import create_mlp


def train_centralized():
    print("Loading dataset...")

    X_train, X_test, y_train, y_test = load_test_dataset()

    input_dim = X_train.shape[1]
    num_classes = len(set(y_train))

    print("Creating model...")
    model = create_mlp(input_dim=input_dim, num_classes=num_classes)

    print("Starting centralized training...")

    model.fit(
        X_train,
        y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )

    print("Evaluating model...")

    y_pred_prob = model.predict(X_test)
    y_pred = y_pred_prob.argmax(axis=1)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\nCentralized Training Results")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-score: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    train_centralized()