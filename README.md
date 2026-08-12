# Used Car Price Prediction

A machine learning regression project that predicts the asking price of used cars based on vehicle characteristics such as brand, model, age, mileage, transmission, ownership, and fuel type.

## Project Overview

The project follows a complete machine learning workflow:

```text
Used Car Dataset
      ↓
Data Cleaning
      ↓
Exploratory Data Analysis
      ↓
Feature Engineering
      ↓
Data Preprocessing
      ↓
Regression Models
      ↓
Model Comparison
      ↓
Price Prediction
```

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn

## Dataset

The project uses an Indian used-car listings dataset containing information about vehicles and their asking prices.

Important columns include:

| Column         | Description                    |
| -------------- | ------------------------------ |
| `Brand`        | Vehicle manufacturer           |
| `model`        | Vehicle model                  |
| `Year`         | Manufacturing year             |
| `Age`          | Vehicle age                    |
| `kmDriven`     | Kilometers driven              |
| `Transmission` | Manual/automatic transmission  |
| `Owner`        | Number/type of previous owners |
| `FuelType`     | Fuel type                      |
| `AskPrice`     | Asking price in INR            |

The dataset is not included in the repository if its size/licensing makes redistribution impractical.

Place the CSV in the project directory as:

```text
used-car-price-prediction/
├── used_car_price_prediction.py
└── used_cars.csv
```

## Data Preprocessing

The project performs:

* Column name normalization
* Currency symbol removal
* Price conversion from strings to numeric values
* Kilometer value cleaning
* Missing-value handling
* Duplicate removal
* Invalid-value filtering
* Outlier removal

For example:

```text
₹ 13,50,000 → 1350000
98,000 km   → 98000
```

## Exploratory Data Analysis

The project analyzes:

* Price distribution
* Car age vs price
* Kilometers driven vs price
* Transmission vs price
* Fuel type vs price
* Most common car brands
* Numerical feature relationships

Visualizations are created using Matplotlib and Seaborn.

## Feature Engineering

Additional features are created to improve prediction:

* `km_per_year`
* `age_group`

The project avoids target leakage by not using features derived directly from the asking price.

## Machine Learning Models

Four regression models are trained and compared:

* Linear Regression
* Ridge Regression
* Random Forest Regressor
* Gradient Boosting Regressor

## Evaluation

Models are evaluated using:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score

The model with the highest R² score is selected as the best-performing model.

## Feature Importance

Random Forest feature importance is analyzed to identify which vehicle characteristics contribute most to price prediction.

## Output

The project generates:

* `car_model_comparison.csv`
* `car_price_predictions.csv`
* `car_feature_importance.csv`

It also displays the corresponding visualizations and prediction results.

## How to Run

Install the dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Place `used_cars.csv` in the same directory as the Python script.

Run:

```bash
python used_car_price_prediction.py
```

## Project Structure

```text
used-car-price-prediction/
│
├── used_car_price_prediction.py
├── used_cars.csv
│
├── car_model_comparison.csv
├── car_price_predictions.csv
├── car_feature_importance.csv
│
└── README.md
```

## Key Learning Outcomes

* Regression modeling
* Feature engineering
* Categorical feature encoding
* Numerical feature scaling
* Data cleaning
* Outlier handling
* Model comparison
* Regression evaluation
* Feature importance analysis
* Data visualization

## Future Improvements

* Hyperparameter tuning with GridSearchCV
* XGBoost/LightGBM comparison
* Interactive Streamlit dashboard
* Deployment as a REST API
* Explainable AI using SHAP
