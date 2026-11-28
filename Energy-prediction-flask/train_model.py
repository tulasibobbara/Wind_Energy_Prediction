import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# -----------------------------
# Create Synthetic Wind Dataset
# -----------------------------

np.random.seed(0)

data_size = 1000

wind_speed = np.random.uniform(0, 25, data_size)
theoretical_power = wind_speed ** 3 * 0.5
wind_direction = np.random.uniform(0, 360, data_size)

power_generated = theoretical_power + np.random.normal(0, 50, data_size)

dataset = pd.DataFrame({
    'Wind Speed': wind_speed,
    'Theoretical_Power_Curve': theoretical_power,
    'Wind Direction': wind_direction,
    'Power Generated': power_generated
})

# -----------------------------
# Prepare Data
# -----------------------------

X = dataset[['Wind Speed', 'Theoretical_Power_Curve', 'Wind Direction']]
y = dataset['Power Generated']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# -----------------------------
# Train Model
# -----------------------------

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Model R2 Score:", r2_score(y_test, y_pred))

# -----------------------------
# Save Model
# -----------------------------

pickle.dump(model, open("wind_energy.pkl", "wb"))

print("Model saved successfully!")