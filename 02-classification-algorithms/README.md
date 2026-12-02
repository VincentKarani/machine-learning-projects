# Supply Chain Late Delivery Prediction & Hyperparameter Tuning

A binary classification machine learning project predicting whether supply chain orders will experience late delivery (`Late_delivery_risk`) using the DataCo Global Supply Chain dataset. The workflow covers preprocessing, baseline model benchmarking, randomized hyperparameter tuning with XGBoost, and comprehensive model evaluation.

## Dataset

* **Source:** DataCo Global Supply Chain Dataset (`DataCoSupplyChainDataset.csv`)
* **Total Records:** 180,519 orders (split 80/20 stratified into 144,415 training rows and 36,104 held-out test rows)
* **Target Variable:** `Late_delivery_risk` (`1` = Late Delivery, `0` = On-Time Delivery)

## Methodology

1. **Leakage Prevention & Feature Selection:** Removed post-outcome variables (`Days for shipping (real)`, `Delivery Status`) and non-predictive identifiers/high-cardinality text fields (customer names, emails, passwords, product images, descriptions, and timestamps) to prevent target leakage and overfitting.
2. **Preprocessing Pipeline:** Built a `scikit-learn` `ColumnTransformer` to prevent data leakage across cross-validation folds:
   * **Numeric Features:** Median imputation (`SimpleImputer`) + standard scaling (`StandardScaler`).
   * **Categorical Features:** Most-frequent imputation (`SimpleImputer`) + one-hot encoding (`OneHotEncoder(handle_unknown="ignore")`).
3. **Baseline Models:** Evaluated three default classifiers on the held-out test set:
   * Logistic Regression (`max_iter=1000`)
   * Random Forest (`n_estimators=100`)
   * XGBoost Classifier (default parameters)
4. **Hyperparameter Tuning:** Applied `RandomizedSearchCV` (3-fold Stratified K-Fold, 12 iterations, optimizing `f1`) on the XGBoost pipeline across `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, and `min_child_weight`.
5. **Best Hyperparameters Found:**
   * `n_estimators`: `400`
   * `max_depth`: `10`
   * `learning_rate`: `0.05`
   * `subsample`: `0.85`
   * `colsample_bytree`: `1.0`
   * `min_child_weight`: `1`

## Results (Held-Out Test Set, $n = 36{,}104$)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.6963 | 0.8428 | 0.5485 | 0.6645 | 0.7412 |
| Random Forest (Baseline) | 0.7006 | 0.8369 | 0.5638 | 0.6737 | 0.7573 |
| XGBoost (Untuned) | 0.7020 | 0.8296 | 0.5745 | 0.6789 | 0.7696 |
| **XGBoost (Tuned)** | **0.7252** | **0.8233** | **0.6351** | **0.7171** | **0.8077** |

### Key Takeaways
* Hyperparameter tuning improved XGBoost test **F1-score by +3.82%** (`0.6789` $\rightarrow$ `0.7171`) and **ROC-AUC by +3.81%** (`0.7696` $\rightarrow$ `0.8077`).
* Recall increased by **+6.06 percentage points** (`0.5745` $\rightarrow$ `0.6351`), capturing significantly more late-delivery risks while maintaining high precision (`0.8233`).
* **Tuned XGBoost Confusion Matrix:** 12,573 True Positives, 13,609 True Negatives, 2,699 False Positives, and 7,223 False Negatives.

## Requirements & Setup

### Prerequisites
* Python 3.9+
* Jupyter Notebook / VS Code / Google Colab

### Installation

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
