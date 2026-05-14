import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split 
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
df= pd.read_csv('stock.csv')
print(df.head())
print("Description:")
print(df.describe())
print("Correlation Matrix:")
print(df.corr)
print("Missing Values:")
print(df.isnull().sum())
print("info:")
print(df.info())
print("After removing duplicates:",df.drop_duplicates(inplace=True))
print("Data Types:")
print(df.dtypes)
# Convert Date column from string to datetime
df['Date'] = pd.to_datetime(df['Date'])
# Check updated data types
print(df.dtypes)
# Features (Input)
X = df[['Open', 'High', 'Low', 'Volume']]

# Target (Output)
y = df['Close']
scaler = MinMaxScaler()

# Scale input features
X_scaled = scaler.fit_transform(X)

# STEP 5: TRAIN-TEST SPLIT

# Split dataset into training and testing data
# shuffle=False keeps time-series order intact
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    shuffle=False
)

# STEP 6: TRAIN MODEL

# Create Linear Regression model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# STEP 7: MAKE PREDICTIONS

# Predict stock prices
y_pred = model.predict(X_test)

# STEP 8: EVALUATE MODEL
# Mean Absolute Error
mae = mean_absolute_error(y_test, y_pred)

# Mean Squared Error
mse = mean_squared_error(y_test, y_pred)

# Root Mean Squared Error
rmse = np.sqrt(mse)

# R2 Score
r2 = r2_score(y_test, y_pred)

# Print evaluation metrics
print("\nModel Evaluation:")
print("MAE :", mae)
print("MSE :", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
# STEP 9: VISUALIZATION


# Plot Actual vs Predicted Prices
plt.figure(figsize=(12,6))

plt.plot(y_test.values, label='Actual Prices')
plt.plot(y_pred, label='Predicted Prices')

plt.title("Actual vs Predicted Stock Prices")
plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.legend()

plt.show()