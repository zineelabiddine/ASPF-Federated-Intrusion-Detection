# src/model.py

import tensorflow as tf


def create_mlp(input_dim: int, num_classes: int) -> tf.keras.Model:
    """
    Simple MLP model for classification.
    Later we can replace this with LSTM, CNN-LSTM, or Transformer.
    """

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),

        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(32, activation="relu"),

        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
# src/model.py

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Create a simple MLP model
def create_local_model(input_dim):
    model = Sequential([
        Dense(64, input_dim=input_dim, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(2, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# Train the local model for each client
def train_local_model(X_train, y_train):
    model = create_local_model(X_train.shape[1])
    model.fit(X_train, y_train, epochs=1, batch_size=64, verbose=0)
    return model