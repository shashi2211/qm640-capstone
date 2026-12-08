"""
Why does RQ1's R^2 plateau near .32? Diagnostics + final model evaluation.
Run after 03_rq1_model_improvement.py (reads its tuned XGBoost parameters).
"""
import glob, json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
import xgboost as xgb
warnings.filterwarnings("ignore")

exec(open("notebooks/03_rq1_model_improvement.py").read().split("rf_report = lambda")[0])  # reuse data prep + feature lists + split
prev_results = json.load(open("results/rq1_improvement_partial.json"))
P = prev_results["xgb_best_params"]
P = {k: (int(v) if k in ("n_estimators", "max_depth", "min_child_weight") else float(v)) for k, v in P.items()}
ALL_NUM = BASE_NUM + STRUCT_NUM + INTENSITY_NUM
OUT = {}

def pipe(num_cols, cat_cols=("state",)):
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), list(num_cols)),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), list(cat_cols))], remainder="drop")
    return Pipeline([("pre", pre), ("m", xgb.XGBRegressor(**P, random_state=SEED, n_jobs=-1, tree_method="hist"))])

# ---------- Diagnostic A: how reliable is the target itself, by county size? ----------
print("DIAGNOSTIC A - Year-over-year reliability of county DME spending (2023 vs 2024), by Original Medicare enrollment")
d = county[["BENES_OM_CNT", y_col, "dme_spend_2023"]].dropna()
d["size_band"] = pd.cut(d["BENES_OM_CNT"], [0, 1000, 2500, 5000, 10000, 1e9], labels=["<1k", "1k-2.5k", "2.5k-5k", "5k-10k", "10k+"])
rel = d.groupby("size_band", observed=True).apply(lambda g: pd.Series({"counties": len(g), "r_2023_vs_2024": g[y_col].corr(g["dme_spend_2023"])}))
print(rel.round(3).to_string())
OUT["reliability_by_size"] = rel.round(3).reset_index().astype({"size_band": str}).to_dict(orient="records")

# ---------- Final tuned model on the report's test set ----------
X = county[ALL_NUM + ["state"]]
final = pipe(ALL_NUM).fit(X.iloc[idx_trainval], y[idx_trainval])
pred = final.predict(X.iloc[idx_test])
yt = y[idx_test]
OUT["final_test"] = {"r2": round(r2_score(yt, pred), 3), "rmse": round(float(np.sqrt(mean_squared_error(yt, pred))), 2),
                     "mae": round(float(mean_absolute_error(yt, pred)), 2), "train_r2": round(r2_score(y[idx_trainval], final.predict(X.iloc[idx_trainval])), 3)}
print("\nFinal tuned XGBoost, report test set:", OUT["final_test"])

# ---------- Diagnostic B: accuracy by county size on the same test set ----------
print("\nDIAGNOSTIC B - Test R2 of the final model, by county size (same held-out test counties)")
te = county.iloc[idx_test].copy(); te["pred"] = pred
for thr in [0, 1000, 2500, 5000]:
    m = te["BENES_OM_CNT"] >= thr
    print(f"   counties with >= {thr:>5} FFS beneficiaries: n={m.sum():4d}  R2={r2_score(te.loc[m, y_col], te.loc[m, 'pred']):.3f}")
    OUT[f"test_r2_min_{thr}_benes"] = {"n": int(m.sum()), "r2": round(r2_score(te.loc[m, y_col], te.loc[m, "pred"]), 3)}
w = te["BENES_OM_CNT"].fillna(te["BENES_OM_CNT"].median())
OUT["test_r2_beneficiary_weighted"] = round(r2_score(te[y_col], te["pred"], sample_weight=w), 3)
print("   beneficiary-weighted test R2 (all test counties):", OUT["test_r2_beneficiary_weighted"])

# ---------- Robustness: 5-fold CV over all 3,193 counties ----------
cv = cross_val_score(pipe(ALL_NUM), X, y, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2", n_jobs=-1)
cv_base = cross_val_score(Pipeline([("pre", ColumnTransformer([("num", SimpleImputer(strategy="median"), BASE_NUM),
                          ("cat", OneHotEncoder(handle_unknown="ignore"), ["census_region"])])),
                          ("m", __import__("sklearn.ensemble", fromlist=["RandomForestRegressor"]).RandomForestRegressor(n_estimators=500, max_depth=7, random_state=SEED, n_jobs=-1))]),
                          county[BASE_NUM + ["census_region"]], y, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2", n_jobs=-1)
OUT["cv5_final"] = {"mean": round(cv.mean(), 3), "sd": round(cv.std(), 3), "folds": [round(v, 3) for v in cv]}
OUT["cv5_report_rf"] = {"mean": round(cv_base.mean(), 3), "sd": round(cv_base.std(), 3), "folds": [round(v, 3) for v in cv_base]}
print(f"\n5-fold CV R2, all 3,193 counties:  report RF = {cv_base.mean():.3f} +/- {cv_base.std():.3f}   |   final XGBoost = {cv.mean():.3f} +/- {cv.std():.3f}")

# ---------- Diagnostic C: forecasting variant (adds prior-year DME spending) ----------
fc = pipe(ALL_NUM + ["dme_spend_2023"]).fit(county[ALL_NUM + ["dme_spend_2023", "state"]].iloc[idx_trainval], y[idx_trainval])
pfc = fc.predict(county[ALL_NUM + ["dme_spend_2023", "state"]].iloc[idx_test])
OUT["forecast_with_prior_year"] = {"r2": round(r2_score(yt, pfc), 3), "rmse": round(float(np.sqrt(mean_squared_error(yt, pfc))), 2)}
print("\nDIAGNOSTIC C - Forecasting variant (+ 2023 DME spending):", OUT["forecast_with_prior_year"])

# ---------- Permutation importance (test set), grouped to readable names ----------
pi = permutation_importance(final, X.iloc[idx_test], yt, n_repeats=15, random_state=SEED, scoring="r2", n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=ALL_NUM + ["state"]).sort_values(ascending=False)
OUT["permutation_importance"] = imp.round(4).to_dict()
print("\nPermutation importance (drop in test R2 when shuffled):"); print(imp.round(4).head(12).to_string())

json.dump(OUT, open("results/rq1_improvement_diagnostics.json", "w"), indent=2, default=str)
