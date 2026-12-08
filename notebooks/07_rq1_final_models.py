"""
Final RQ1 model comparison used in the Final Report.
Design: 80% training / 20% held-out test (same test counties as earlier work, random_state=42);
all hyperparameter tuning and model selection by 5-fold cross-validation INSIDE the training data;
imputation, scaling, and encoding fitted on training folds only (sklearn Pipelines).
Produces: results/rq1_final.json, figures fig17-fig19, and OLS significance tests.
"""
import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import statsmodels.api as sm
import xgboost as xgb, lightgbm as lgb
warnings.filterwarnings("ignore")
exec(open("notebooks/03_rq1_model_improvement.py").read().split("rf_report = lambda")[0])
prev = json.load(open("results/rq1_improvement_partial.json"))
PX = {k: (int(v) if k in ("n_estimators", "max_depth", "min_child_weight") else float(v)) for k, v in prev["xgb_best_params"].items()}
PL = {k: (int(v) if k in ("n_estimators", "num_leaves", "min_child_samples", "subsample_freq") else float(v)) for k, v in prev["lgb_best_params"].items()}
ALL_NUM = BASE_NUM + STRUCT_NUM + INTENSITY_NUM
kf = KFold(5, shuffle=True, random_state=SEED)

def P(num, cat, model, scale=False):
    steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    pre = ColumnTransformer([("num", Pipeline(steps), num), ("cat", OneHotEncoder(handle_unknown="ignore", drop="first" if scale else None), cat)])
    return Pipeline([("pre", pre), ("m", model)])

models = [
    ("Baseline (training mean)", BASE_NUM, ["census_region"], DummyRegressor(strategy="mean"), False),
    ("OLS, 11 core features (original design)", BASE_NUM, ["census_region"], LinearRegression(), True),
    ("Random Forest, 11 core features (original design)", BASE_NUM, ["census_region"], RandomForestRegressor(n_estimators=500, max_depth=7, random_state=SEED, n_jobs=-1), False),
    ("OLS, expanded (22 numeric + state)", ALL_NUM, ["state"], LinearRegression(), True),
    ("Ridge, expanded (alpha by CV)", ALL_NUM, ["state"], RidgeCV(alphas=np.logspace(-2, 3, 30)), True),
    ("Random Forest, expanded", ALL_NUM, ["state"], RandomForestRegressor(n_estimators=500, max_depth=7, random_state=SEED, n_jobs=-1), False),
    ("LightGBM, expanded (tuned)", ALL_NUM, ["state"], lgb.LGBMRegressor(**PL, random_state=SEED, verbose=-1, n_jobs=-1), False),
    ("XGBoost, expanded (tuned) - BEST", ALL_NUM, ["state"], xgb.XGBRegressor(**PX, random_state=SEED, n_jobs=-1, tree_method="hist"), False),
]
rows, fitted = [], {}
for name, num, cat, mdl, sc in models:
    X = county[num + cat]
    cv = cross_val_score(P(num, cat, mdl, sc), X.iloc[idx_trainval], y[idx_trainval], cv=kf, scoring="r2", n_jobs=-1)
    pipe = P(num, cat, mdl, sc).fit(X.iloc[idx_trainval], y[idx_trainval])
    ptr, pte = pipe.predict(X.iloc[idx_trainval]), pipe.predict(X.iloc[idx_test])
    rows.append({"model": name, "train_r2": round(r2_score(y[idx_trainval], ptr), 3), "cv_r2": round(cv.mean(), 3), "cv_sd": round(cv.std(), 3),
                 "test_r2": round(r2_score(y[idx_test], pte), 3), "train_rmse": round(float(np.sqrt(mean_squared_error(y[idx_trainval], ptr))), 2),
                 "test_rmse": round(float(np.sqrt(mean_squared_error(y[idx_test], pte))), 2), "test_mae": round(float(mean_absolute_error(y[idx_test], pte)), 2)})
    fitted[name] = (pipe, pte); print(rows[-1])
base_rmse = rows[0]["test_rmse"]
for r in rows: r["rmse_gain_vs_baseline_pct"] = round((base_rmse - r["test_rmse"]) / base_rmse * 100, 1)

# ---- OLS significance (statsmodels, training data, drop-first state dummies) ----
Xs = county[ALL_NUM + ["state"]].iloc[idx_trainval].copy()
for c in ALL_NUM: Xs[c] = Xs[c].fillna(county[c].iloc[idx_trainval].median())
Xs = pd.get_dummies(Xs, columns=["state"], drop_first=True, dtype=float)
Xz = Xs.copy(); Xz[ALL_NUM] = (Xz[ALL_NUM] - Xz[ALL_NUM].mean()) / Xz[ALL_NUM].std()
ols = sm.OLS(y[idx_trainval], sm.add_constant(Xz)).fit()
sig = ols.pvalues[ALL_NUM][ols.pvalues[ALL_NUM] < .05].index.tolist()
coefs = pd.DataFrame({"beta_std": ols.params[ALL_NUM].round(2), "p": ols.pvalues[ALL_NUM].round(4)}).sort_values("p")
n_state_dummies = Xs.shape[1] - len(ALL_NUM)
OLS = {"k_predictors": int(Xs.shape[1]), "n_numeric": len(ALL_NUM), "n_state_dummies": int(n_state_dummies),
       "n_train": int(len(idx_trainval)), "F": round(float(ols.fvalue), 2), "F_p": float(ols.f_pvalue),
       "df_model": int(ols.df_model), "df_resid": int(ols.df_resid), "r2_train": round(ols.rsquared, 3), "adj_r2_train": round(ols.rsquared_adj, 3),
       "significant_numeric_p05": sig, "coefs": coefs.reset_index().rename(columns={"index": "feature"}).to_dict(orient="records")}
print("\nOLS:", {k: v for k, v in OLS.items() if k != "coefs"}); print(coefs.to_string())

# ---- figures ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
best_pipe, best_pred = fitted["XGBoost, expanded (tuned) - BEST"]; ols_pred = fitted["OLS, expanded (22 numeric + state)"][1]; yt = y[idx_test]
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.scatter(best_pred, yt - best_pred, s=14, alpha=.45, color="#1E2761"); ax.axhline(0, color="red", ls="--")
ax.set_xlabel("Fitted DME spending per beneficiary ($), tuned XGBoost"); ax.set_ylabel("Residual ($)")
ax.set_title("RQ1 best model: residuals vs. fitted (639 test counties)"); plt.tight_layout(); plt.savefig("figures/fig17_rq1_xgb_residuals.png", dpi=200); plt.close()
fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.scatter(yt, ols_pred, s=13, alpha=.35, color="#2E9E8F", label=f"OLS expanded (test R\u00b2 = {r2_score(yt, ols_pred):.3f})")
ax.scatter(yt, best_pred, s=13, alpha=.45, color="#1E2761", label=f"Tuned XGBoost (test R\u00b2 = {r2_score(yt, best_pred):.3f})")
lim = [min(yt.min(), best_pred.min()), max(yt.max(), best_pred.max())]; ax.plot(lim, lim, color="gray", ls="--", label="Perfect prediction")
ax.set_xlabel("Actual DME spending per beneficiary ($)"); ax.set_ylabel("Predicted ($)"); ax.legend(fontsize=8.5)
ax.set_title("RQ1: actual vs. predicted, test set"); plt.tight_layout(); plt.savefig("figures/fig18_rq1_actual_vs_predicted.png", dpi=200); plt.close()
rank = pd.Series(json.load(open("results/rq1_feature_selection.json"))["rank"]).sort_values()
nice = {"HH_EPISODES_PER_1000_BENES": "Home health episodes /1,000", "EM_EVNTS_PER_1000_BENES": "E&M visits /1,000", "state": "State",
        "OP_VISITS_PER_1000_BENES": "Outpatient visits /1,000", "suppliers_per_10k": "DME suppliers /10,000", "ER_VISITS_PER_1000_BENES": "ER visits /1,000",
        "HOSPC_CVRD_STAYS_PER_1000_BENES": "Hospice stays /1,000", "median_hh_income": "Median household income", "log_ffs_benes": "County size (log FFS benes)",
        "AMBLNC_EVNTS_PER_1000_BENES": "Ambulance events /1,000", "ACUTE_HOSP_READMSN_PCT": "Readmission rate", "BENE_RACE_HSPNC_PCT": "% Hispanic",
        "BENE_FEML_PCT": "% female", "BENE_RACE_OTHR_PCT": "% other race", "IRF_CVRD_STAYS_PER_1000_BENES": "IRF stays /1,000",
        "IP_CVRD_STAYS_PER_1000_BENES": "Inpatient stays /1,000", "BENE_AVG_AGE": "Average age", "BENE_RACE_WHT_PCT": "% White",
        "SNF_CVRD_STAYS_PER_1000_BENES": "SNF stays /1,000", "BENE_DUAL_PCT": "% dual-eligible", "MA_PRTCPTN_RATE": "MA penetration",
        "poverty_rate": "Poverty rate", "BENE_RACE_BLACK_PCT": "% Black"}
fig, ax = plt.subplots(figsize=(6.6, 5.4))
cols = ["#1E2761" if ("1,000" in nice[i] or "Readmission" in nice[i]) else ("#C9733A" if i == "state" else "#8FA3B8") for i in rank.index]
ax.barh([nice[i] for i in rank.index], rank.values, color=cols)
ax.set_xlabel("Drop in CV R\u00b2 when shuffled (training data only)")
ax.set_title("RQ1 best model: permutation feature importance")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#1E2761", label="Care-intensity measure"), Patch(color="#C9733A", label="Geography (state)"),
                   Patch(color="#8FA3B8", label="Demographic / economic / supply")], fontsize=8.5, loc="lower right")
plt.tight_layout(); plt.savefig("figures/fig19_rq1_feature_importance.png", dpi=200); plt.close()

json.dump({"table": rows, "ols": OLS, "xgb_params": PX, "lgb_params": PL}, open("results/rq1_final.json", "w"), indent=2, default=str)
print("\nsaved")
