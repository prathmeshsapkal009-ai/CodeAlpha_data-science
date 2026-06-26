import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("car data.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())


df["Car_Age"] = 2026 - df["Year"]

df.drop("Year", axis=1, inplace=True)

df = pd.get_dummies(
    df,
    columns=["Fuel_Type", "Selling_type", "Transmission", "Car_Name"],
    drop_first=True
)

X = df.drop("Selling_Price", axis=1)
Y = df["Selling_Price"]

X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)


model = LinearRegression()
model.fit(X_train, Y_train)

Y_pred = model.predict(X_test)

print("\nModel Evaluation")

mae = mean_absolute_error(Y_test, Y_pred)
print("Mean Absolute Error (MAE):", mae)

mse = mean_squared_error(Y_test, Y_pred)
print("Mean Squared Error (MSE):", mse)

rmse = np.sqrt(mse)
print("Root Mean Squared Error (RMSE):", rmse)

r2 = r2_score(Y_test, Y_pred)
print("R² Score:", r2)

plt.figure(figsize=(8,6))
plt.scatter(Y_test, Y_pred)
plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Actual vs Predicted Selling Price")
plt.grid(True)
plt.show()

new_car = X.iloc[[10]]
prediction = model.predict(new_car)

print("\nPredicted Selling Price for Sample Car: ₹", round(prediction[0], 2))