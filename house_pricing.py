from libraries import *

#load datasets
df_train = pd.read_csv('F://ML//datas//house_prices//df_train_clean.csv')
df_test = pd.read_csv('F://ML//datas//house_prices//df_test_clean.csv')
original_test = pd.read_csv('F://ML//datas//house_prices//test.csv')
df_test = pd.read_csv('F://ML//datas//house_prices//df_test_clean.csv')
df_test = df_test.drop(columns='SalePrice')
#train-test split
X = df_train.drop(columns='SalePrice')
y = df_train['SalePrice']

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

#LINEARREGRESSION
LR = LinearRegression()
LR.fit(X_train, y_train)
y_val_LR = LR.predict(X_val)
#LR RESULTS

print("LR Eval")
print("RMSE:", np.sqrt(mean_squared_error(y_val, y_val_LR)))
print("Rsqrd:", r2_score(y_val, y_val_LR))

y_test_LR = LR.predict(df_test)
submission_LR = pd.DataFrame({
    'Id' : original_test['Id'],
    'SalePrice' : y_test_LR
})
submission_LR.to_csv('F://ML//datas//house_prices//predictions_linear_regression.csv', index=False)
print("LR saved")

#XGBoost Regressor + RandomizedSearchCV
param_grid = {
    'n_estimators': stats.randint(100, 500),
    'max_depth': stats.randint(3, 10),
    'learning_rate': stats.uniform(0.01, 0.3),
    'subsample': stats.uniform(0.7, 0.3),
    'colsample_bytree': stats.uniform(0.7, 0.3)
}

xgb = XGBRegressor(
    objective = 'reg:squarederror',
    random_state = 42,
    n_jobs = -1
)

search = RandomizedSearchCV(
    estimator = xgb,
    param_distributions=param_grid,
    n_iter=20,
    scoring='neg_root_mean_squared_error',
    cv = 3,
    verbose= 1,
    random_state= 42,
    n_jobs= -1
)

search.fit(X_train, y_train)

best_xgb = search.best_estimator_
y_val_xgb = best_xgb.predict(X_val)

#XGBoost Results

print("XGBOOST EVAL")
print("Best parameters:", search.best_params_)
print("RMSE:", np.sqrt(mean_squared_error(y_val, y_val_xgb)))
print("Rsqrd:", r2_score(y_val, y_val_xgb))

#Predict testset
y_test_xgb = best_xgb.predict(df_test)
submission_xgb = pd.DataFrame({
    'Id' : original_test['Id'],
    'SalePrice' : y_test_xgb
})

submission_xgb.to_csv('F://ML//datas//house_prices//predictions_xgboost.csv', index=False)
print("XGBoost Saved")

#RandomFOREST

param_grid_rf = {
    'n_estimators': stats.randint(100, 500),
    'max_depth': stats.randint(5, 30),
    'min_samples_split': stats.randint(2, 10),
    'min_samples_leaf': stats.randint(1, 10),
    'max_features': ['auto', 'sqrt', 'log2']
}

rf = RandomForestRegressor(random_state=42, n_jobs = -1)

search_rf = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid_rf,
    n_iter=20,
    scoring='neg_root_mean_squared_error',
    cv=3,
    verbose=1,
    random_state=42,
    n_jobs=-1
)

search_rf.fit(X_train, y_train)
best_rf = search_rf.best_estimator_
y_val_rf = best_rf.predict(X_val)

print("RandomForest Eval")
print("Best parameters:", search_rf.best_params_)
print("RMSE:", np.sqrt(mean_squared_error(y_val, y_val_rf)))
print("Rsqrd:", r2_score(y_val, y_val_rf))

#predict testset
y_test_rf = best_rf.predict(df_test)
submission_rf = pd.DataFrame({
    'Id' : original_test['Id'],
    'SalePrice' : y_test_rf
})
submission_rf.to_csv('F://ML//datas//house_prices//predictions_random_forest.csv', index=False)
print("RandomForest Saved")

#QUICK MODEL PERFORMANCE SUMMARY
print("Model Performance Summary")
print(f"Linear Regression  | RMSE: {np.sqrt(mean_squared_error(y_val, y_val_LR)):.2f} | R²: {r2_score(y_val, y_val_LR):.4f}")
print(f"XGBoost Regressor  | RMSE: {np.sqrt(mean_squared_error(y_val, y_val_xgb)):.2f} | R²: {r2_score(y_val, y_val_xgb):.4f}")
print(f"Random Forest      | RMSE: {np.sqrt(mean_squared_error(y_val, y_val_rf)):.2f} | R²: {r2_score(y_val, y_val_rf):.4f}")