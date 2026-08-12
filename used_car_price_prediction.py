# ============================================================
# USED CAR PRICE PREDICTION
# Dataset: Indian Used Cars
# ============================================================

import os
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. LOAD DATA
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

FILE_PATH = os.path.join(
    BASE_DIR,
    "used_cars.csv"
)

df = pd.read_csv(FILE_PATH)

print("=" * 60)
print("USED CAR PRICE PREDICTION")
print("=" * 60)

print("\nOriginal Shape:")
print(df.shape)

print("\nOriginal Columns:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())


# ============================================================
# 2. CLEAN COLUMN NAMES
# ============================================================

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
)

# Rename dataset-specific columns
df = df.rename(columns={
    "kmdriven": "km_driven",
    "fueltype": "fuel_type",
    "posteddate": "posted_date",
    "additioninfo": "additional_info",
    "askprice": "price"
})

print("\nCleaned Columns:")
print(df.columns.tolist())


# ============================================================
# 3. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "brand",
    "model",
    "year",
    "age",
    "km_driven",
    "transmission",
    "owner",
    "fuel_type",
    "price"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


# ============================================================
# 4. CLEAN PRICE
# ============================================================

# Example:
# ₹ 1,95,000
# ₹ 13,50,000
#
# Convert them into:
# 195000
# 1350000

df["price"] = (
    df["price"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("₹", "", regex=False)
    .str.replace("Rs.", "", regex=False)
    .str.replace("Rs", "", regex=False)
    .str.strip()
)

# Extract numeric values
df["price"] = pd.to_numeric(
    df["price"],
    errors="coerce"
)


# ============================================================
# 5. CLEAN KILOMETERS
# ============================================================

# Example:
# "98,000 km"
# "190000 km"

df["km_driven"] = (
    df["km_driven"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("km", "", regex=False)
    .str.strip()
)

df["km_driven"] = pd.to_numeric(
    df["km_driven"],
    errors="coerce"
)


# ============================================================
# 6. CLEAN NUMERIC COLUMNS
# ============================================================

for column in [
    "year",
    "age"
]:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ============================================================
# 7. BASIC DATA CLEANING
# ============================================================

# Remove duplicate rows
df = df.drop_duplicates()

# Remove rows without target
df = df.dropna(
    subset=["price"]
)

# Remove invalid values
df = df[
    (df["price"] > 0) &
    (df["km_driven"] >= 0) &
    (df["year"] >= 1980) &
    (df["year"] <= 2026) &
    (df["age"] >= 0)
]

print("\nShape After Basic Cleaning:")
print(df.shape)


# ============================================================
# 8. MISSING VALUES
# ============================================================

print("\nMissing Values:")
print(
    df.isnull()
    .sum()
    .sort_values(ascending=False)
)


# ============================================================
# 9. BASIC STATISTICS
# ============================================================

print("\nNumerical Statistics:")
print(
    df[
        [
            "year",
            "age",
            "km_driven",
            "price"
        ]
    ].describe()
)


# ============================================================
# 10. EXPLORATORY DATA ANALYSIS
# ============================================================

# ------------------------------------------------------------
# PRICE DISTRIBUTION
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    df["price"],
    bins=50,
    kde=True
)

plt.title("Used Car Price Distribution")
plt.xlabel("Price (INR)")
plt.ylabel("Number of Cars")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# CAR AGE VS PRICE
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="age",
    y="price",
    alpha=0.4
)

plt.title("Car Age vs Price")
plt.xlabel("Car Age (Years)")
plt.ylabel("Price (INR)")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# KM DRIVEN VS PRICE
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="km_driven",
    y="price",
    alpha=0.4
)

plt.title("Kilometers Driven vs Price")
plt.xlabel("Kilometers Driven")
plt.ylabel("Price (INR)")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# TRANSMISSION VS PRICE
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="transmission",
    y="price"
)

plt.title("Price Distribution by Transmission")
plt.xlabel("Transmission")
plt.ylabel("Price (INR)")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# FUEL TYPE VS PRICE
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="fuel_type",
    y="price"
)

plt.title("Price Distribution by Fuel Type")
plt.xlabel("Fuel Type")
plt.ylabel("Price (INR)")

plt.xticks(rotation=30)

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# TOP BRANDS
# ------------------------------------------------------------

top_brands = (
    df["brand"]
    .value_counts()
    .head(10)
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=top_brands.values,
    y=top_brands.index
)

plt.title("Top 10 Car Brands by Number of Listings")
plt.xlabel("Number of Listings")
plt.ylabel("Brand")

plt.tight_layout()
plt.show()


# ============================================================
# 11. REMOVE EXTREME PRICE OUTLIERS
# ============================================================

# Instead of removing cars using arbitrary prices,
# use percentile-based filtering.

lower_price = df["price"].quantile(0.01)
upper_price = df["price"].quantile(0.99)

print("\nPrice boundaries:")
print("1st percentile:", lower_price)
print("99th percentile:", upper_price)

df = df[
    (df["price"] >= lower_price) &
    (df["price"] <= upper_price)
]

print("\nShape After Outlier Removal:")
print(df.shape)


# ============================================================
# 12. FEATURE ENGINEERING
# ============================================================

# Price per kilometer is NOT used as a feature because it
# directly depends on the target price and would cause leakage.

# Create a simple mileage category
df["km_per_year"] = (
    df["km_driven"] /
    (df["age"] + 1)
)

# Create age groups
df["age_group"] = pd.cut(
    df["age"],
    bins=[
        -1,
        3,
        6,
        10,
        15,
        np.inf
    ],
    labels=[
        "0-3 Years",
        "4-6 Years",
        "7-10 Years",
        "11-15 Years",
        "15+ Years"
    ]
)


# ============================================================
# 13. SELECT FEATURES
# ============================================================

features = [
    "brand",
    "model",
    "year",
    "age",
    "km_driven",
    "km_per_year",
    "transmission",
    "owner",
    "fuel_type",
    "age_group"
]

X = df[features].copy()

y = df["price"].copy()


print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print("price")


# ============================================================
# 14. NUMERIC / CATEGORICAL FEATURES
# ============================================================

numeric_features = [
    "year",
    "age",
    "km_driven",
    "km_per_year"
]

categorical_features = [
    "brand",
    "model",
    "transmission",
    "owner",
    "fuel_type",
    "age_group"
]


# ============================================================
# 15. PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# ============================================================
# 16. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Samples:")
print(len(X_train))

print("\nTesting Samples:")
print(len(X_test))


# ============================================================
# 17. LINEAR REGRESSION
# ============================================================

linear_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            LinearRegression()
        )
    ]
)

linear_model.fit(
    X_train,
    y_train
)

linear_predictions = (
    linear_model.predict(X_test)
)


# ============================================================
# 18. RIDGE REGRESSION
# ============================================================

ridge_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            Ridge(alpha=10)
        )
    ]
)

ridge_model.fit(
    X_train,
    y_train
)

ridge_predictions = (
    ridge_model.predict(X_test)
)


# ============================================================
# 19. RANDOM FOREST
# ============================================================

random_forest_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            RandomForestRegressor(
                n_estimators=300,
                max_depth=None,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

random_forest_model.fit(
    X_train,
    y_train
)

rf_predictions = (
    random_forest_model.predict(
        X_test
    )
)


# ============================================================
# 20. GRADIENT BOOSTING
# ============================================================

gradient_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                random_state=42
            )
        )
    ]
)

gradient_model.fit(
    X_train,
    y_train
)

gradient_predictions = (
    gradient_model.predict(
        X_test
    )
)


# ============================================================
# 21. MODEL EVALUATION
# ============================================================

def evaluate_model(
    model_name,
    actual,
    predicted
):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    r2 = r2_score(
        actual,
        predicted
    )

    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


results = []

results.append(
    evaluate_model(
        "Linear Regression",
        y_test,
        linear_predictions
    )
)

results.append(
    evaluate_model(
        "Ridge Regression",
        y_test,
        ridge_predictions
    )
)

results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        rf_predictions
    )
)

results.append(
    evaluate_model(
        "Gradient Boosting",
        y_test,
        gradient_predictions
    )
)


# ============================================================
# 22. MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame(
    results
)

print("\n")
print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    comparison.round(2)
)


# ============================================================
# 23. SELECT BEST MODEL
# ============================================================

best_model_name = (
    comparison
    .sort_values(
        "R2",
        ascending=False
    )
    .iloc[0]["Model"]
)

print("\nBest Model:")
print(best_model_name)


prediction_map = {
    "Linear Regression":
        linear_predictions,

    "Ridge Regression":
        ridge_predictions,

    "Random Forest":
        rf_predictions,

    "Gradient Boosting":
        gradient_predictions
}

best_predictions = prediction_map[
    best_model_name
]


# ============================================================
# 24. ACTUAL VS PREDICTED PRICE
# ============================================================

plt.figure(figsize=(9, 7))

sns.scatterplot(
    x=y_test,
    y=best_predictions,
    alpha=0.5
)

min_value = min(
    y_test.min(),
    best_predictions.min()
)

max_value = max(
    y_test.max(),
    best_predictions.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.title(
    f"Actual vs Predicted Price - {best_model_name}"
)

plt.xlabel("Actual Price (INR)")
plt.ylabel("Predicted Price (INR)")

plt.tight_layout()
plt.show()


# ============================================================
# 25. PREDICTION ERROR DISTRIBUTION
# ============================================================

residuals = (
    y_test.values -
    best_predictions
)

plt.figure(figsize=(10, 6))

sns.histplot(
    residuals,
    bins=50,
    kde=True
)

plt.title("Prediction Error Distribution")
plt.xlabel("Actual Price - Predicted Price")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# ============================================================
# 26. FEATURE IMPORTANCE
# ============================================================

# Feature importance is available for tree-based models.

rf_preprocessor = (
    random_forest_model
    .named_steps["preprocessor"]
)

rf_model = (
    random_forest_model
    .named_steps["model"]
)

# Get transformed feature names
feature_names = (
    rf_preprocessor
    .get_feature_names_out()
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

importance_df = (
    importance_df
    .sort_values(
        "Importance",
        ascending=False
    )
)

print("\n")
print("=" * 60)
print("TOP 20 FEATURE IMPORTANCES")
print("=" * 60)

print(
    importance_df.head(20)
)


plt.figure(figsize=(10, 8))

sns.barplot(
    data=importance_df.head(20),
    x="Importance",
    y="Feature"
)

plt.title(
    "Random Forest - Top 20 Feature Importances"
)

plt.tight_layout()
plt.show()


# ============================================================
# 27. SAMPLE PREDICTIONS
# ============================================================

prediction_results = X_test.copy()

prediction_results["ActualPrice"] = (
    y_test.values
)

prediction_results["PredictedPrice"] = (
    np.round(
        best_predictions,
        2
    )
)

prediction_results["AbsoluteError"] = (
    np.round(
        np.abs(
            prediction_results["ActualPrice"]
            -
            prediction_results["PredictedPrice"]
        ),
        2
    )
)


print("\n")
print("=" * 60)
print("SAMPLE PREDICTIONS")
print("=" * 60)

print(
    prediction_results[
        [
            "brand",
            "model",
            "year",
            "km_driven",
            "ActualPrice",
            "PredictedPrice",
            "AbsoluteError"
        ]
    ].head(15)
)


# ============================================================
# 28. MOST EXPENSIVE BRANDS
# ============================================================

brand_prices = (
    df.groupby("brand")["price"]
    .agg(
        ["mean", "count"]
    )
    .sort_values(
        "mean",
        ascending=False
    )
)

# Only brands with at least 20 listings
brand_prices = brand_prices[
    brand_prices["count"] >= 20
]

print("\n")
print("=" * 60)
print("TOP BRANDS BY AVERAGE PRICE")
print("=" * 60)

print(
    brand_prices.head(10)
)


# ============================================================
# 29. SAVE RESULTS
# ============================================================

comparison.to_csv(
    os.path.join(
        BASE_DIR,
        "car_model_comparison.csv"
    ),
    index=False
)

prediction_results.to_csv(
    os.path.join(
        BASE_DIR,
        "car_price_predictions.csv"
    ),
    index=False
)

importance_df.to_csv(
    os.path.join(
        BASE_DIR,
        "car_feature_importance.csv"
    ),
    index=False
)


# ============================================================
# 30. FINAL SUMMARY
# ============================================================

best_r2 = (
    comparison
    .sort_values(
        "R2",
        ascending=False
    )
    .iloc[0]["R2"]
)

best_mae = (
    comparison
    .sort_values(
        "R2",
        ascending=False
    )
    .iloc[0]["MAE"]
)

print("\n")
print("=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)

print(
    "Total cars analyzed:",
    len(df)
)

print(
    "Number of features:",
    len(features)
)

print(
    "Models trained:",
    len(comparison)
)

print(
    "Best model:",
    best_model_name
)

print(
    "Best R²:",
    round(best_r2, 4)
)

print(
    "Best MAE:",
    round(best_mae, 2),
    "INR"
)

print("\nAnalysis completed successfully.")