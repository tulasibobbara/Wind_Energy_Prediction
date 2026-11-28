
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# ==========================================
# 1. CREATE SYNTHETIC WIND ENERGY DATASET
# ==========================================

np.random.seed(0)

data_size = 1000

# Generate wind speed between 0 and 25 m/s
wind_speed = np.random.uniform(0, 25, data_size)

# Calculate theoretical power using a simplified formula
theoretical_power = 0.5 * (wind_speed ** 3)

# Generate wind direction between 0 and 360 degrees
wind_direction = np.random.uniform(0, 360, data_size)

# Generate power output with random noise
power_generated = (
    theoretical_power
    + np.random.normal(0, 50, data_size)
)

# Power output cannot be negative
power_generated = np.maximum(power_generated, 0)

# Create DataFrame
dataset = pd.DataFrame({
    "Wind Speed": wind_speed,
    "Theoretical_Power_Curve": theoretical_power,
    "Wind Direction": wind_direction,
    "Power Generated": power_generated
})

print("\nDataset created successfully!")
print("\nFirst five rows:")
print(dataset.head())

# ==========================================
# 2. PREPARE INPUT FEATURES AND TARGET
# ==========================================

# Keep the feature order consistent with app.py
X = dataset[
    [
        "Wind Speed",
        "Theoretical_Power_Curve",
        "Wind Direction"
    ]
]

y = dataset["Power Generated"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=0
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# 3. TRAIN RANDOM FOREST REGRESSION MODEL
# ==========================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=0,
    n_jobs=-1
)

print("\nTraining the model...")

model.fit(X_train, y_train)

print("Model training completed!")

# ==========================================
# 4. EVALUATE THE MODEL
# ==========================================

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n========== MODEL EVALUATION ==========")
print(f"R2 Score : {r2:.4f}")
print(f"MAE      : {mae:.2f}")
print(f"RMSE     : {rmse:.2f}")
print("======================================")

# ==========================================
# 5. SAVE THE TRAINED MODEL
# ==========================================

# Save model in the same directory as this script
model_path = Path(__file__).resolve().parent / "wind_energy.pkl"

with open(model_path, "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")
print("Model location:", model_path)

# ==========================================
# 6. TEST A SAMPLE PREDICTION
# ==========================================

sample_input = pd.DataFrame(
    [[10, 0.5 * (10 ** 3), 180]],
    columns=[
        "Wind Speed",
        "Theoretical_Power_Curve",
        "Wind Direction"
    ]
)

sample_prediction = model.predict(sample_input)[0]

print("\n========== SAMPLE PREDICTION ==========")
print("Wind Speed       : 10 m/s")
print("Theoretical Power: 500")
print("Wind Direction   : 180 degrees")
print(f"Predicted Output : {sample_prediction:.2f}")
print("=======================================")
