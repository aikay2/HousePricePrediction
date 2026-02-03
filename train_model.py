import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# -----------------------------
# Simple synthetic dataset
# Features:
# [bedrooms, bathrooms, size_in_sqm]
# -----------------------------

X = np.array([
    [2, 1, 60],
    [3, 2, 80],
    [4, 3, 120],
    [3, 2, 100],
    [5, 4, 200],
    [1, 1, 40],
    [2, 2, 70],
], dtype=float)

# Prices (in arbitrary units, e.g. thousands)
y = np.array([
    30000,
    50000,
    90000,
    65000,
    150000,
    20000,
    45000,
], dtype=float)

# -----------------------------
# Simple Keras regression model
# -----------------------------

model = Sequential([
    Dense(8, activation="relu", input_shape=(3,)),
    Dense(1)  # Linear output for regression
])

model.compile(
    optimizer=Adam(learning_rate=0.01),
    loss="mse"
)

# Train model
model.fit(X, y, epochs=300, verbose=0)

# Save model in .h5 format
model.save("model.h5")

print("Model trained and saved as model.h5")
