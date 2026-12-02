# EPL Player Goals Prediction (2024/25 Season)

A machine learning regression pipeline built to predict Premier League player goal tallies using key attacking metrics (`Shots On Target`, `Touches`, and `Minutes` played).

## Dataset
- **File:** `epl_player_stats_24_25.csv`
- **Features ($X$):** `Shots On Target`, `Touches`, `Minutes`
- **Target ($y$):** `Goals`
- **Preprocessing:** Missing values in selected columns are dropped, and features are standardized using `StandardScaler` after an 80/20 train-test split (`random_state=42`).

## Models Evaluated & Results
Five regression algorithms were trained and compared on the test set:

| Model Name | RMSE | MSE | $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **KNN Regressor ($k=5$, distance-weighted)** | **2.404** | **5.78** | **0.3848** |
| Ridge Regression (L2, $\alpha=1.0$) | 2.697 | 7.27 | 0.2256 |
| Linear Regression | 2.697 | 7.27 | 0.2255 |
| ElasticNet (L1+L2, $\alpha=1.0$) | 2.887 | 8.34 | 0.1124 |
| Lasso Regression (L1, $\alpha=1.0$) | 2.953 | 8.72 | 0.0716 |

## Setup & Usage
1. Place `epl_player_stats_24_25.csv` in your working directory (update the file path in cell 1 if needed).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
