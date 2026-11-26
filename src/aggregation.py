# src/aggregation.py

import numpy as np

# Function to average weights from clients
def average_weights(client_weights):
    # Transpose the weights to group them by layer
    avg_weights = []
    for weights in zip(*client_weights):
        avg_weights.append(np.mean(weights, axis=0))
    return avg_weights