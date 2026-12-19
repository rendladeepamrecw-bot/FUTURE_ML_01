# Sales & Demand Forecasting

## Future Interns – Machine Learning Internship
**Task 1: Sales & Demand Forecasting**

## Project Overview

This project uses historical retail transaction data to analyze sales patterns and predict daily sales using Machine Learning.

A Random Forest Regressor is trained using time-based and historical sales features to forecast daily sales.

## Dataset

- **Dataset:** Online Retail Dataset
- **Original records:** 541,909
- **Original columns:** 8
- **Cleaned records:** 524,878
- **Daily records after filling missing dates:** 374

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Excel Dataset
- VS Code

## Project Workflow

1. Load the retail dataset.
2. Check missing values and duplicate records.
3. Clean transaction data.
4. Calculate total sales.
5. Aggregate transactions into daily sales.
6. Fill missing calendar dates with zero sales.
7. Visualize daily sales trends.
8. Create time-based features.
9. Generate historical sales features.
10. Split data into training and testing sets chronologically.
11. Train a Random Forest Regressor.
12. Evaluate model performance.
13. Visualize actual and predicted sales.
14. Analyze feature importance.
15. Export prediction results and evaluation metrics.

## Features Used

- Year
- Month
- Day
- DayOfWeek
- IsWeekend
- Lag_1
- Lag_7
- Rolling_Mean_7

## Model Used

**Random Forest Regressor**

Parameters:

- n_estimators = 200
- max_depth = 10
- random_state = 42

## Model Performance

| Metric | Result |
|---|---:|
| MAE | 13,843.28 |
| MSE | 566,679,078.26 |
| RMSE | 23,805.02 |
| R² Score | 0.3992 |

## Project Outputs

- Daily sales dataset
- Daily sales trend chart
- Feature-engineered dataset
- Actual vs Predicted sales chart
- Feature importance chart
- Sales predictions CSV
- Model evaluation metrics CSV

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/rendladeepamrecw-bot/FUTURE_ML_01.git
```

### 2. Open the project folder

```bash
cd FUTURE_ML_01
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

```bash
python main.py
```

## Project Structure

```text
FUTURE_ML_01/
│
├── dataset/
│   └── Online Retail.xlsx
│
├── outputs/
│   ├── daily_sales.csv
│   ├── daily_sales_features.csv
│   ├── daily_sales_trend.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── sales_predictions.csv
│   └── model_metrics.csv
│
├── notebooks/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Conclusion

This project demonstrates data preprocessing, exploratory data analysis, feature engineering, machine learning model training, evaluation, and sales forecasting using Python.

Developed as part of the **Future Interns Machine Learning Internship Program**.

## GitHub Repository

https://github.com/rendladeepamrecw-bot/FUTURE_ML_01