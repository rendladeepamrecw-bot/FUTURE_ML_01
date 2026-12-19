
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Create output folder if it does not exist
os.makedirs("outputs", exist_ok=True)


# ==================================================
# STEP 1: LOAD DATASET
# ==================================================

print("\nSTEP 1: LOADING DATASET")

file_path = "dataset/Online Retail.xlsx"

df = pd.read_excel(file_path)

print("Dataset loaded successfully!")
print("Original dataset shape:", df.shape)
print("\nDataset columns:")
print(df.columns.tolist())


# ==================================================
# STEP 2: CHECK MISSING VALUES
# ==================================================

print("\nSTEP 2: CHECKING MISSING VALUES")

print(df.isnull().sum())


# ==================================================
# STEP 3: CHECK DUPLICATES
# ==================================================

print("\nSTEP 3: CHECKING DUPLICATES")

print("Duplicate rows:", df.duplicated().sum())


# ==================================================
# STEP 4: DATA CLEANING
# ==================================================

print("\nSTEP 4: DATA CLEANING")

df = df.drop_duplicates()

# Remove cancelled transactions
df = df[
    ~df["InvoiceNo"].astype(str).str.startswith("C")
]

# Remove invalid quantities and prices
df = df[df["Quantity"] > 0]
df = df[df["UnitPrice"] > 0]

# Remove rows without descriptions
df = df.dropna(subset=["Description"])

print("Data cleaning completed!")
print("Cleaned dataset shape:", df.shape)


# ==================================================
# STEP 5: CALCULATE SALES
# ==================================================

print("\nSTEP 5: CALCULATING SALES")

df["Sales"] = df["Quantity"] * df["UnitPrice"]

total_sales = df["Sales"].sum()

print("Total sales amount:", round(total_sales, 2))


# ==================================================
# STEP 6: DAILY SALES AGGREGATION
# ==================================================

print("\nSTEP 6: DAILY SALES AGGREGATION")

df["Date"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()

daily_sales = (
    df.groupby("Date")["Sales"]
    .sum()
    .reset_index()
)

daily_sales["Date"] = pd.to_datetime(daily_sales["Date"])

# Include missing calendar dates with zero sales
daily_sales = daily_sales.set_index("Date")
daily_sales = daily_sales.asfreq("D", fill_value=0)
daily_sales = daily_sales.rename_axis("Date").reset_index()

print("\nFirst 10 days of sales:")
print(daily_sales.head(10))

print("\nDaily sales dataset shape:")
print(daily_sales.shape)


# ==================================================
# STEP 7: SAVE DAILY SALES DATASET
# ==================================================

print("\nSTEP 7: SAVING DAILY SALES DATASET")

daily_sales.to_csv(
    "outputs/daily_sales.csv",
    index=False
)

print("Daily sales dataset saved successfully!")


# ==================================================
# STEP 8: VISUALIZE DAILY SALES
# ==================================================

print("\nSTEP 8: VISUALIZING DAILY SALES")

plt.figure(figsize=(12, 6))

plt.plot(
    daily_sales["Date"],
    daily_sales["Sales"],
    label="Daily Sales"
)

plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales Amount")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("outputs/daily_sales_trend.png")
plt.close()

print("Daily sales trend chart saved successfully!")


# ==================================================
# STEP 9: FEATURE ENGINEERING
# ==================================================

print("\nSTEP 9: FEATURE ENGINEERING")

# Calendar features
daily_sales["Year"] = daily_sales["Date"].dt.year
daily_sales["Month"] = daily_sales["Date"].dt.month
daily_sales["Day"] = daily_sales["Date"].dt.day
daily_sales["DayOfWeek"] = daily_sales["Date"].dt.dayofweek

daily_sales["IsWeekend"] = (
    daily_sales["DayOfWeek"] >= 5
).astype(int)

# Historical sales features
daily_sales["Lag_1"] = daily_sales["Sales"].shift(1)

daily_sales["Lag_7"] = daily_sales["Sales"].shift(7)

# Average sales of previous seven days
daily_sales["Rolling_Mean_7"] = (
    daily_sales["Sales"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

print("\nHistorical sales features:")
print(
    daily_sales[
        [
            "Date",
            "Sales",
            "Lag_1",
            "Lag_7",
            "Rolling_Mean_7"
        ]
    ].head(12)
)

# Save feature dataset
daily_sales.to_csv(
    "outputs/daily_sales_features.csv",
    index=False
)

print("\nFeature engineering completed successfully!")


# ==================================================
# STEP 10: PREPARE TRAINING AND TESTING DATA
# ==================================================

print("\nSTEP 10: PREPARING TRAINING AND TESTING DATA")

# Remove rows with missing historical features
model_data = daily_sales.dropna().copy()

# Input features
features = [
    "Year",
    "Month",
    "Day",
    "DayOfWeek",
    "IsWeekend",
    "Lag_1",
    "Lag_7",
    "Rolling_Mean_7"
]

X = model_data[features]
y = model_data["Sales"]

# Chronological 80:20 split
split_index = int(len(model_data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nTraining period:")
print(
    model_data["Date"].iloc[0],
    "to",
    model_data["Date"].iloc[split_index - 1]
)

print("\nTesting period:")
print(
    model_data["Date"].iloc[split_index],
    "to",
    model_data["Date"].iloc[-1]
)

print("\nTraining and testing data prepared successfully!")


# ==================================================
# STEP 11: TRAIN RANDOM FOREST MODEL
# ==================================================

print("\nSTEP 11: TRAINING RANDOM FOREST MODEL")

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

print("Random Forest model trained successfully!")

# Generate predictions
y_pred = model.predict(X_test)

print("\nFirst 10 predicted sales:")
print(y_pred[:10])


# ==================================================
# STEP 12: MODEL EVALUATION
# ==================================================

print("\nSTEP 12: MODEL EVALUATION")

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

print("\nModel evaluation completed successfully!")


# ==================================================
# STEP 13: ACTUAL VS PREDICTED SALES CHART
# ==================================================

print("\nSTEP 13: CREATING PREDICTION CHART")

plt.figure(figsize=(12, 6))

plt.plot(
    model_data["Date"].iloc[split_index:],
    y_test.values,
    label="Actual Sales"
)

plt.plot(
    model_data["Date"].iloc[split_index:],
    y_pred,
    label="Predicted Sales"
)

plt.title("Actual vs Predicted Daily Sales")
plt.xlabel("Date")
plt.ylabel("Sales Amount")
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("outputs/actual_vs_predicted.png")
plt.close()

print("Prediction chart saved successfully!")


# ==================================================
# STEP 14: FEATURE IMPORTANCE
# ==================================================

print("\nSTEP 14: FEATURE IMPORTANCE")

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig("outputs/feature_importance.png")
plt.close()

print("Feature importance chart saved successfully!")


# ==================================================
# STEP 15: SAVE MODEL RESULTS
# ==================================================

print("\nSTEP 15: SAVING MODEL RESULTS")

results = pd.DataFrame({
    "Date": model_data["Date"].iloc[split_index:].values,
    "Actual_Sales": y_test.values,
    "Predicted_Sales": y_pred
})

results.to_csv(
    "outputs/sales_predictions.csv",
    index=False
)

metrics = pd.DataFrame({
    "Metric": ["MAE", "MSE", "RMSE", "R2 Score"],
    "Value": [mae, mse, rmse, r2]
})

metrics.to_csv(
    "outputs/model_metrics.csv",
    index=False
)

print("Prediction results saved successfully!")
print("Model metrics saved successfully!")

print("\n===================================")
print("SALES FORECASTING PROJECT COMPLETED")
print("===================================")
