# ============================================================
# CAR PRICE PREDICTION USING MACHINE LEARNING
# ============================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

# ============================================================
# Load Dataset
# Replace with your dataset path
# ============================================================

df = pd.read_csv(r"C:\Users\Dell\Downloads\car data (1).csv")

# Display first rows
print("First 5 rows:")
print(df.head())

# ============================================================
# Dataset Information
# ============================================================

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================
# Feature Engineering
# ============================================================

# Age of car
df['Car_Age'] = 2025 - df['Year']

# Drop Year column
df.drop('Year', axis=1, inplace=True)

# ============================================================
# Encoding Categorical Variables
# ============================================================

encoder = LabelEncoder()

df['Fuel_Type'] = encoder.fit_transform(df['Fuel_Type'])
df['Selling_type'] = encoder.fit_transform(df['Selling_type'])
df['Transmission'] = encoder.fit_transform(df['Transmission'])
df['Car_Name'] = encoder.fit_transform(df['Car_Name'])

# ============================================================
# Correlation Heatmap
# ============================================================

plt.figure(figsize=(10,7))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# ============================================================
# Features and Target
# ============================================================

X = df.drop('Selling_Price', axis=1)
y = df['Selling_Price']

# ============================================================
# Train-Test Split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ============================================================
# Model Training
# ============================================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ============================================================
# Prediction
# ============================================================

y_pred = model.predict(X_test)

# ============================================================
# Model Evaluation
# ============================================================

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------------")
print("Mean Absolute Error:", mae)
print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)
print("R² Score:", r2)

# ============================================================
# Actual vs Predicted Prices
# ============================================================

plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.show()

# ============================================================
# Feature Importance
# ============================================================

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance.sort_values().plot(
    kind='barh',
    figsize=(10,6)
)

plt.title("Feature Importance")
plt.xlabel("Importance")
plt.show()

# ============================================================
# Sample Prediction
# ============================================================

sample = X_test.iloc[[0]]
prediction = model.predict(sample)

print("\nPredicted Price:", prediction[0])
print("Actual Price:", y_test.iloc[0])