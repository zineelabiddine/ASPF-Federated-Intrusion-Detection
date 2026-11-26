# src/evaluation.py

from sklearn.metrics import accuracy_score

# Evaluate the global model on test data
def evaluate_model(global_model, X_test, y_test):
    y_pred = np.argmax(global_model.predict(X_test), axis=1)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy