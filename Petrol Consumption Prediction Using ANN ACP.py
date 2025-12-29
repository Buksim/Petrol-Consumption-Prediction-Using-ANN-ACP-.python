import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# -----------------------------
# Sample numerical dataset
# (Area, Bedrooms, Age)
# -----------------------------
X = np.array([
    [1200, 3, 10],
    [1500, 4, 5],
    [800, 2, 20],
    [2000, 5, 2],
    [950, 2, 15],
    [1800, 4, 7]
])

# House prices (target)
y = np.array([
    300000,
    400000,
    200000,
    500000,
    250000,
    420000
])

# -----------------------------
# Build Neural Network
# -----------------------------
model = Sequential()

model.add(Dense(16, activation='relu', input_shape=(3,)))
model.add(Dense(8, activation='relu'))
model.add(Dense(1))   # Output layer (price)

# Compile model
model.compile(
    optimizer=Adam(learning_rate=0.01),
    loss='mse',
    metrics=['mae']
)

# -----------------------------
# Train model
# -----------------------------
model.fit(X, y, epochs=100, verbose=1)

# -----------------------------
# Evaluate model
# -----------------------------
loss, mae = model.evaluate(X, y)
print("Mean Absolute Error:", mae)

# -----------------------------
# Predict new house price
# -----------------------------
new_house = np.array([[1600, 3, 8]])
predicted_price = model.predict(new_house)

print("Predicted House Price:", predicted_price[0][0])
