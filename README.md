# House Prices: Advanced Regression Techniques

This project predicts house prices using advanced machine learning models applied to the Ames Housing dataset.

---

##  Project Structure
- `libraries.py` - Importing libraries.
- `preprocessing.py` - Data cleaning and feature engineering.
- `house_pricing.py` - Machine learning pipeline including model training, evaluation, and test prediction.
- `df_train_clean.csv`, `df_test_clean.csv`, `df_merged_clean.csv` - Preprocessed datasets.

---

## Preprocessing Pipeline

1. **Dataset Merge**
   - Combine train and test sets with an indicator column (`is_train`) to ensure consistent processing.

2. **Dropping Columns**
   - Dropped irrelevant or high-missing-value columns such as `Id`, `Alley`, `Utilities`, `FireplaceQu`, etc.

3. **Feature Engineering**
   - Created binary features: `HasPool`, `HasFence`, `HasMiscFeature` to indicate presence/absence of features.

4. **Ordinal Encoding**
   - Mapped quality-related columns (`ExterQual`, `BsmtQual`, etc.) to integers based on quality scale.

5. **Binary Feature Mapping**
   - Encoded `PavedDrive` with values `{N: 0, P: 1, Y: 2}`.

6. **Handling Missing Values**
   - Filled features representing absence with `"None"`.
   - Used mode for categorical columns where missing values are genuine data issues.
   - Filled any remaining object columns with `"None"`.

7. **One-Hot Encoding**
   - Applied to nominal categorical columns with `pd.get_dummies(drop_first=True)` to avoid multicollinearity.

8. **Splitting Back**
   - Re-separated into `df_train_clean` and `df_test_clean` using `is_train` indicator.

---

## Machine Learning Pipeline

### Models Used:
- **Linear Regression**
- **XGBoost Regressor** (with `RandomizedSearchCV` for hyperparameter tuning)
- **Random Forest Regressor** (also with `RandomizedSearchCV`)

### Process:
- Training set split into training and validation (80/20).
- Models trained and validated using:
  - **RMSE**: Root Mean Squared Error (lower is better)
  - **R²**: Coefficient of Determination (closer to 1 is better)
- Predictions saved for each model using original `Id` column from test set.

---

## Output Files

- `predictions_linear_regression.csv`
- `predictions_xgboost.csv`
- `predictions_random_forest.csv`

---

## Author Notes

- Project modularized for clarity: separate scripts for preprocessing and modeling.
- Uses efficient hyperparameter tuning with `RandomizedSearchCV`.
- All numeric and categorical data is appropriately cleaned and encoded.