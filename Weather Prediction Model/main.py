# Weather Prediction Model — Machine Learning
# Regression & Random Forest | RMSE Comparison

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# -----------------------------
# 1. Create synthetic dataset
# -----------------------------
np.random.seed(42)

n_samples = 3000  # multi-year daily weather data

temperature = np.random.normal(15, 10, n_samples)
humidity = np.random.uniform(30, 90, n_samples)
wind_speed = np.random.uniform(0, 15, n_samples)
pressure = np.random.normal(1013, 10, n_samples)

# Target: next-day temperature
next_day_temp = (
    temperature * 0.6
    - humidity * 0.05
    + wind_speed * 0.3
    + np.random.normal(0, 2, n_samples)
)

df = pd.DataFrame({
    "temperature": temperature,
    "humidity": humidity,
    "wind_speed": wind_speed,
    "pressure": pressure,
    "next_day_temperature": next_day_temp
})

df.to_csv("weather_data.csv", index=False)

# -----------------------------
# 2. Train-test split
# -----------------------------
X = df.drop("next_day_temperature", axis=1)
y = df["next_day_temperature"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 3. Baseline model
# -----------------------------
baseline_pred = np.full(len(y_test), y_train.mean())
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))

# -----------------------------
# 4. Linear Regression
# -----------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))

# -----------------------------
# 5. Random Forest
# -----------------------------
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))

# -----------------------------
# 6. Results
# -----------------------------
print("\nWeather Prediction Model Results")
print("--------------------------------")
print(f"Baseline RMSE         : {baseline_rmse:.2f}")
print(f"Linear Regression RMSE: {lr_rmse:.2f}")
print(f"Random Forest RMSE    : {rf_rmse:.2f}")

improvement = ((baseline_rmse - rf_rmse) / baseline_rmse) * 100
print(f"\nRMSE Reduction vs Baseline: {improvement:.2f}%")
