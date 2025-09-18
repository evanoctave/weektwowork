import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.base import clone
from sklearn.datasets import fetch_california_housing
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

RANDOM_STATE = 42

# ---load data--
data = fetch_california_housing(as_frame = True)
df = data.frame.copy()
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# ---20% of data for testing---
X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state = RANDOM_STATE, shuffle = True)

# ---remaining 80% split into 60/20 for training and validation
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state = RANDOM_STATE, shuffle = True)

# ---create model and pipeline + helper method to calculate RMSE---
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

baseline_pipeline = make_pipeline(
    StandardScaler(),
    LinearRegression()
)
poly_pipeline = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False), StandardScaler(), LinearRegression())
    
# ---evaluation (train -> val)---
baseline = clone(baseline_pipeline)
baseline.fit(X_train, y_train)
y_val_pred_base = baseline.predict(X_val)
rmse_holdout_base = rmse(y_val, y_val_pred_base)
    
#   Polynomial
poly = clone(poly_pipeline)
poly.fit(X_train, y_train)
y_val_pred_poly = poly.predict(X_val)
rmse_holdout_poly = rmse(y_val, y_val_pred_poly)
    
print(f"Baseline RMSE: {rmse_holdout_base}")
print(f"Polynomial RMSE: {rmse_holdout_poly}")

# ---5-fold KFold on TRAINING split (robust estimate)---
kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def kfold_rmse_estimate(model_pipeline, X_data, y_data, kf_obj):
    rmses = []
    X_np = X_data.values if hasattr(X_data, 'values') else X_data
    y_np = y_data.values if hasattr(y_data, 'values') else y_data
    for train_idx, val_idx in kf_obj.split(X_np, y_np):
        X_train, X_val = X_np[train_idx], X_np[val_idx]
        y_train, y_val = y_np[train_idx], y_np[val_idx]
        model = clone(model_pipeline)
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val)
        rmses.append(rmse(y_val, y_val_pred))
    return np.mean(rmses), np.std(rmses), rmses

print("\n5-fold KFold results (on training set): ")
mean_base, std_base, folds_base = kfold_rmse_estimate(baseline_pipeline, X_train, y_train, kf)
mean_poly, std_poly, folds_poly = kfold_rmse_estimate(poly_pipeline, X_train, y_train, kf)

print(f"Baseline RMSE: {mean_base} +/- {std_base}")
print(f"Polynomial RMSE: {mean_poly} +/- {std_poly}")

print(f"\nBaseline 5-fold CV RMSE: {mean_base:.4f} +/- {std_base:.4f}")
print(f"Polynomial 5-fold CV RMSE: {mean_poly:.4f} +/- {std_poly:.4f}")

# --- Final model: train on train+val, evaluate on test set---
X_train_plus_val = pd.concat([X_train, X_val], axis=0)
y_train_plus_val = pd.concat([y_train, y_val], axis=0)

final_base = clone(baseline_pipeline)
final_base.fit(X_train_plus_val, y_train_plus_val)
y_test_pred_base = final_base.predict(X_test)
rmse_test_base = rmse(y_test, y_test_pred_base)

final_poly = clone(poly_pipeline)
final_poly.fit(X_train_plus_val, y_train_plus_val)
y_test_pred_poly = final_poly.predict(X_test)
rmse_test_poly = rmse(y_test, y_test_pred_poly)

print(f"\nFinal test RMSE - Baseline: {rmse_test_base:.4f}")
print(f"\nFinal test RMSE - Poly (deg=2): {rmse_test_poly:.4f}")

# ---deliverable pandas dataframe---
results = pd.DataFrame([
    {"model": "Baseline (LinearRegression)", "method": "holdout (train->val)", "rmse_mean": rmse_holdout_base, "rmse_std": np.nan},
    {"model": "Baseline (LinearRegression)", "method": "5-fold KFold (on train)", "rmse_mean": mean_base, "rmse_std": std_base},
    {"model": "Baseline (LinearRegression)", "method": "final test (train+val->test)", "rmse_mean": rmse_test_base, "rmse_std": np.nan},
    {"model": "Polynomial (deg=2)", "method": "holdout (train->val)", "rmse_mean": rmse_holdout_poly, "rmse_std": np.nan},
    {"model": "Polynomial (deg=2)", "method": "5-fold KFold (on train)", "rmse_mean": mean_poly, "rmse_std": std_poly},
    {"model": "Polynomial (deg=2)", "method": "final test (train+val->test)", "rmse_mean": rmse_test_poly, "rmse_std": np.nan},
])
print("\nDeliverable as pandas table:")
print(results.to_string(index=False))

# ---stratify by a binned feature, *do this part later*---
