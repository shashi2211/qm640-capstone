"""
RQ1 model improvement experiments (response to mentor feedback: R^2 = .23 is low).

Design rules:
  * Same cleaned county file and the SAME 20% held-out test set as the final
    report (train_test_split, random_state=42), so every number is comparable.
  * No target leakage: excludes total-spending columns (they contain DME),
    every DME_* column, and payment-share (*_PCT of spending) columns.
  * Imputation and encoding are fit inside sklearn Pipelines on training data
    only; hyperparameters are tuned with 5-fold CV on the training data only.
  * Each change is added one step at a time (ablation) so its contribution is
    measured, not assumed.
Run from the repository root:  python notebooks/03_rq1_model_improvement.py
"""
import glob, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, cross_val_score, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
DATA, RAW = "data/", "data/raw/"
SEED = 42
RESULTS = {}

county = pd.read_csv(DATA + "clean_county_geographic.csv", low_memory=False)
y_col = "DME_MDCR_STDZD_PYMT_PC"

def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace("*", "", regex=False).replace(["", "nan"], np.nan), errors="coerce")

# ---------------- feature tiers ----------------
BASE_NUM = ["BENE_AVG_AGE", "BENE_DUAL_PCT", "BENE_FEML_PCT", "BENE_RACE_BLACK_PCT", "BENE_RACE_HSPNC_PCT",
            "suppliers_per_10k", "median_hh_income", "poverty_rate"]
STRUCT_NUM = ["MA_PRTCPTN_RATE", "log_ffs_benes", "BENE_RACE_WHT_PCT", "BENE_RACE_OTHR_PCT"]
INTENSITY_NUM = ["ER_VISITS_PER_1000_BENES", "IP_CVRD_STAYS_PER_1000_BENES", "ACUTE_HOSP_READMSN_PCT",
                 "SNF_CVRD_STAYS_PER_1000_BENES", "HH_EPISODES_PER_1000_BENES", "HOSPC_CVRD_STAYS_PER_1000_BENES",
                 "EM_EVNTS_PER_1000_BENES", "OP_VISITS_PER_1000_BENES", "AMBLNC_EVNTS_PER_1000_BENES",
                 "IRF_CVRD_STAYS_PER_1000_BENES"]

for col in STRUCT_NUM + INTENSITY_NUM:
    if col in county.columns:
        county[col] = to_num(county[col])
county["BENES_OM_CNT"] = to_num(county["BENES_OM_CNT"])
county["log_ffs_benes"] = np.log1p(county["BENES_OM_CNT"])

# Leakage guard: none of the predictors may be a DME field or a total/share-of-spending field.
for col in BASE_NUM + STRUCT_NUM + INTENSITY_NUM:
    assert not col.startswith("DME") and "TOT_MDCR" not in col and "PYMT_PCT" not in col, col

# Prior-year DME spending (forecasting variant only, reported separately)
geo = pd.concat([pd.read_csv(f, low_memory=False) for f in sorted(glob.glob(RAW + "geographic_variation_full_part_*.csv"))],
                ignore_index=True)
prev = geo[(geo.BENE_GEO_LVL == "County") & (geo.BENE_AGE_LVL == "All") & (geo.YEAR == 2023)][["BENE_GEO_CD", y_col]].copy()
prev["dme_spend_2023"] = to_num(prev[y_col])
county = county.merge(prev[["BENE_GEO_CD", "dme_spend_2023"]], on="BENE_GEO_CD", how="left")

y = county[y_col].astype(float).values
idx = np.arange(len(county))
idx_trainval, idx_test = train_test_split(idx, test_size=0.20, random_state=SEED)       # same test set as report
idx_train, idx_val = train_test_split(idx_trainval, test_size=0.25, random_state=SEED)   # report's 60/20 inner split
baseline_mean = y[idx_train].mean()

def evaluate(name, model, num_cols, cat_cols, train_idx, note=""):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop=None), cat_cols),
    ], remainder="drop")
    pipe = Pipeline([("pre", pre), ("model", model)])
    X = county[num_cols + cat_cols]
    pipe.fit(X.iloc[train_idx], y[train_idx])
    pred_te = pipe.predict(X.iloc[idx_test])
    pred_tr = pipe.predict(X.iloc[train_idx])
    out = {
        "train_n": int(len(train_idx)), "n_features": len(num_cols) + len(cat_cols),
        "train_r2": round(r2_score(y[train_idx], pred_tr), 3),
        "test_r2": round(r2_score(y[idx_test], pred_te), 3),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y[idx_test], pred_te))), 2),
        "test_mae": round(float(mean_absolute_error(y[idx_test], pred_te)), 2),
        "note": note,
    }
    RESULTS[name] = out
    print(f"{name:62s} train R2={out['train_r2']:.3f}  TEST R2={out['test_r2']:.3f}  RMSE=${out['test_rmse']:.2f}  MAE=${out['test_mae']:.2f}")
    return pipe

rf_report = lambda: RandomForestRegressor(n_estimators=500, max_depth=7, random_state=SEED, n_jobs=-1)

print("=" * 120)
print("STEP 0 - Reproduce the final report's RQ1 numbers")
evaluate("0a OLS, 11 features (region), 60% train  [REPORT]", LinearRegression(), BASE_NUM, ["census_region"], idx_train)
evaluate("0b RF,  11 features (region), 60% train  [REPORT]", rf_report(), BASE_NUM, ["census_region"], idx_train)
print("\nSTEP 1 - Use train+validation (80%) for fitting; tuning now done by 5-fold CV instead of a fixed validation set")
evaluate("1  RF,  11 features (region), 80% train", rf_report(), BASE_NUM, ["census_region"], idx_trainval)
print("\nSTEP 2 - Replace 4 Census regions with 50 states (state-level DME administration)")
evaluate("2a OLS, state instead of region", LinearRegression(), BASE_NUM, ["state"], idx_trainval)
evaluate("2b RF,  state instead of region", rf_report(), BASE_NUM, ["state"], idx_trainval)
print("\nSTEP 3 - Add structural covariates (MA penetration, county size, remaining race shares)")
evaluate("3a OLS, + structural", LinearRegression(), BASE_NUM + STRUCT_NUM, ["state"], idx_trainval)
evaluate("3b RF,  + structural", rf_report(), BASE_NUM + STRUCT_NUM, ["state"], idx_trainval)
print("\nSTEP 4 - Add local care-intensity measures (non-DME utilization per 1,000)")
evaluate("4a OLS, + care intensity", LinearRegression(), BASE_NUM + STRUCT_NUM + INTENSITY_NUM, ["state"], idx_trainval)
evaluate("4b Ridge (CV alpha), + care intensity", RidgeCV(alphas=np.logspace(-2, 3, 30)), BASE_NUM + STRUCT_NUM + INTENSITY_NUM, ["state"], idx_trainval)
evaluate("4c RF,  + care intensity", rf_report(), BASE_NUM + STRUCT_NUM + INTENSITY_NUM, ["state"], idx_trainval)

with open("results/rq1_improvement_partial.json", "w") as f:
    json.dump(RESULTS, f, indent=2)

# ======================================================================
# STEP 5 - Gradient boosting, tuned with 5-fold CV on the training data only
# ======================================================================
print("\nSTEP 5 - Gradient boosting (LightGBM / XGBoost), hyperparameters tuned by 5-fold CV on the 80% training data")
ALL_NUM = BASE_NUM + STRUCT_NUM + INTENSITY_NUM
cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)

def make_pre(num_cols, cat_cols, scale=False):
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(num_steps), num_cols),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)], remainder="drop")

X_all = county[ALL_NUM + ["state"]]
Xtv, ytv = X_all.iloc[idx_trainval], y[idx_trainval]

lgb_pipe = Pipeline([("pre", make_pre(ALL_NUM, ["state"])),
                     ("model", lgb.LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=-1))])
lgb_space = {
    "model__n_estimators": [300, 500, 800, 1200],
    "model__learning_rate": [0.01, 0.02, 0.03, 0.05],
    "model__num_leaves": [7, 15, 31],
    "model__min_child_samples": [10, 20, 40, 60],
    "model__subsample": [0.7, 0.8, 1.0], "model__subsample_freq": [1],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__reg_lambda": [0, 1, 5, 10],
}
lgb_search = RandomizedSearchCV(lgb_pipe, lgb_space, n_iter=40, cv=cv5, scoring="r2", random_state=SEED, n_jobs=-1)
lgb_search.fit(Xtv, ytv)
print("   LightGBM best 5-fold CV R2 on training data:", round(lgb_search.best_score_, 3))
RESULTS["lgb_best_params"] = {k.replace("model__", ""): v for k, v in lgb_search.best_params_.items()}
best_lgb = lgb_search.best_estimator_.named_steps["model"]
evaluate("5a LightGBM (tuned), all features + state", best_lgb, ALL_NUM, ["state"], idx_trainval)

xgb_pipe = Pipeline([("pre", make_pre(ALL_NUM, ["state"])),
                     ("model", xgb.XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist"))])
xgb_space = {
    "model__n_estimators": [300, 500, 800, 1200],
    "model__learning_rate": [0.01, 0.02, 0.03, 0.05],
    "model__max_depth": [2, 3, 4, 5],
    "model__min_child_weight": [1, 5, 10, 20],
    "model__subsample": [0.7, 0.8, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__reg_lambda": [1, 5, 10],
}
xgb_search = RandomizedSearchCV(xgb_pipe, xgb_space, n_iter=40, cv=cv5, scoring="r2", random_state=SEED, n_jobs=-1)
xgb_search.fit(Xtv, ytv)
print("   XGBoost best 5-fold CV R2 on training data:", round(xgb_search.best_score_, 3))
RESULTS["xgb_best_params"] = {k.replace("model__", ""): (float(v) if isinstance(v, (np.floating,)) else v) for k, v in xgb_search.best_params_.items()}
best_xgb = xgb_search.best_estimator_.named_steps["model"]
evaluate("5b XGBoost (tuned), all features + state", best_xgb, ALL_NUM, ["state"], idx_trainval)

# ======================================================================
# STEP 6 - Log-transform the (right-skewed) target during training; evaluate in dollars
# ======================================================================
print("\nSTEP 6 - Train on log(spending), back-transform predictions to dollars for evaluation")
evaluate("6a XGBoost (tuned) on log target", TransformedTargetRegressor(regressor=xgb.XGBRegressor(**{**best_xgb.get_params()}), func=np.log1p, inverse_func=np.expm1),
         ALL_NUM, ["state"], idx_trainval)
evaluate("6b Ridge on log target", TransformedTargetRegressor(regressor=RidgeCV(alphas=np.logspace(-2, 3, 30)), func=np.log1p, inverse_func=np.expm1),
         ALL_NUM, ["state"], idx_trainval)

# ======================================================================
# STEP 7 - Simple ensemble: average of tuned XGBoost and Ridge
# ======================================================================
print("\nSTEP 7 - Ensemble (mean of tuned XGBoost + Ridge)")
p_xgb = Pipeline([("pre", make_pre(ALL_NUM, ["state"])), ("m", xgb.XGBRegressor(**best_xgb.get_params()))]).fit(Xtv, ytv)
p_rdg = Pipeline([("pre", make_pre(ALL_NUM, ["state"], scale=True)), ("m", RidgeCV(alphas=np.logspace(-2, 3, 30)))]).fit(Xtv, ytv)
p_lgb = Pipeline([("pre", make_pre(ALL_NUM, ["state"])), ("m", lgb.LGBMRegressor(**best_lgb.get_params()))]).fit(Xtv, ytv)
Xte = X_all.iloc[idx_test]
ens = (p_xgb.predict(Xte) + p_rdg.predict(Xte) + p_lgb.predict(Xte)) / 3
RESULTS["7  Ensemble (XGBoost + LightGBM + Ridge)"] = {"test_r2": round(r2_score(y[idx_test], ens), 3),
    "test_rmse": round(float(np.sqrt(mean_squared_error(y[idx_test], ens))), 2), "test_mae": round(float(mean_absolute_error(y[idx_test], ens)), 2)}
r = RESULTS["7  Ensemble (XGBoost + LightGBM + Ridge)"]
print(f"{'7  Ensemble (XGBoost + LightGBM + Ridge)':62s} TEST R2={r['test_r2']:.3f}  RMSE=${r['test_rmse']:.2f}  MAE=${r['test_mae']:.2f}")

with open("results/rq1_improvement_partial.json", "w") as f:
    json.dump(RESULTS, f, indent=2, default=str)
