"""Sensitivity: pooled 3-year (2022-2024) DME spending target, the small-area noise-reduction
approach used in the geographic-variation literature. Same features, same test counties."""
import json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
warnings.filterwarnings("ignore")
exec(open("notebooks/03_rq1_model_improvement.py").read().split("rf_report = lambda")[0])
P = json.load(open("results/rq1_improvement_partial.json"))["xgb_best_params"]
P = {k: (int(v) if k in ("n_estimators", "max_depth", "min_child_weight") else float(v)) for k, v in P.items()}
ALL_NUM = BASE_NUM + STRUCT_NUM + INTENSITY_NUM
OUT = {}

# fix: size-band reliability table with all bands shown
d = county[["BENES_OM_CNT", y_col, "dme_spend_2023"]].dropna().copy()
d["band"] = pd.cut(d["BENES_OM_CNT"], [0, 1000, 2500, 5000, 10000, 1e9], labels=["<1k", "1k-2.5k", "2.5k-5k", "5k-10k", "10k+"], include_lowest=True)
rows = []
for b in ["<1k", "1k-2.5k", "2.5k-5k", "5k-10k", "10k+"]:
    g = d[d["band"] == b]
    rows.append({"band": b, "counties": len(g), "r_2023_vs_2024": round(g[y_col].corr(g["dme_spend_2023"]), 3)})
print(pd.DataFrame(rows).to_string(index=False)); OUT["reliability_by_size"] = rows

# pooled target: mean of 2022, 2023, 2024 standardized per-capita DME spending, capped with the same IQR rule
yrs = {}
for yr in (2022, 2023, 2024):
    s = geo[(geo.BENE_GEO_LVL == "County") & (geo.BENE_AGE_LVL == "All") & (geo.YEAR == yr)][["BENE_GEO_CD", y_col]].copy()
    s[f"y{yr}"] = to_num(s[y_col]); yrs[yr] = s[["BENE_GEO_CD", f"y{yr}"]]
pool = yrs[2022].merge(yrs[2023], on="BENE_GEO_CD", how="outer").merge(yrs[2024], on="BENE_GEO_CD", how="outer")
pool["y_pooled"] = pool[["y2022", "y2023", "y2024"]].mean(axis=1)
c2 = county.merge(pool[["BENE_GEO_CD", "y_pooled"]], on="BENE_GEO_CD", how="left")
q1, q3 = c2["y_pooled"].quantile([.25, .75]); c2["y_pooled"] = c2["y_pooled"].clip(upper=q3 + 1.5 * (q3 - q1))
c2["y_pooled"] = c2["y_pooled"].fillna(c2["y_pooled"].median())
yp = c2["y_pooled"].values

def pipe():
    pre = ColumnTransformer([("num", SimpleImputer(strategy="median"), ALL_NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), ["state"])])
    return Pipeline([("pre", pre), ("m", xgb.XGBRegressor(**P, random_state=SEED, n_jobs=-1, tree_method="hist"))])
X = c2[ALL_NUM + ["state"]]
m = pipe().fit(X.iloc[idx_trainval], yp[idx_trainval]); pr = m.predict(X.iloc[idx_test])
OUT["pooled_test"] = {"r2": round(r2_score(yp[idx_test], pr), 3), "rmse": round(float(np.sqrt(mean_squared_error(yp[idx_test], pr))), 2)}
cv = cross_val_score(pipe(), X, yp, cv=KFold(5, shuffle=True, random_state=SEED), scoring="r2", n_jobs=-1)
OUT["pooled_cv5"] = {"mean": round(cv.mean(), 3), "sd": round(cv.std(), 3)}
print("\nPooled 2022-2024 target, tuned XGBoost:  test R2 =", OUT["pooled_test"]["r2"], "| 5-fold CV R2 =", OUT["pooled_cv5"])
json.dump(OUT, open("results/rq1_pooled_target.json", "w"), indent=2, default=str)

# ---- Figure: RQ1 ablation chart (report Figure 7) ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = json.load(open("results/rq1_improvement_partial.json")); d = json.load(open("results/rq1_improvement_diagnostics.json")); pt = OUT
steps = [("Report model: RF, 11 features, 4 regions", p["0b RF,  11 features (region), 60% train  [REPORT]"]["test_r2"], "#B0B7C0"),
 ("+ fit on 80% (CV tuning replaces fixed val. set)", p["1  RF,  11 features (region), 80% train"]["test_r2"], "#2E6E9E"),
 ("+ 50 states, MA penetration, county size (OLS)", p["3a OLS, + structural"]["test_r2"], "#2E6E9E"),
 ("+ local care-intensity measures (OLS)", p["4a OLS, + care intensity"]["test_r2"], "#2E6E9E"),
 ("+ tuned XGBoost (5-fold CV search)", p["5b XGBoost (tuned), all features + state"]["test_r2"], "#1E2761"),
 ("Sensitivity: pooled 2022-24 target", pt["pooled_test"]["r2"], "#9AA5B1")][::-1]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [2.0, 1.1]})
a1.barh([s[0] for s in steps], [s[1] for s in steps], color=[s[2] for s in steps])
for i, s in enumerate(steps): a1.text(s[1] + 0.004, i, f"{s[1]:.3f}", va="center")
a1.set_xlim(0, 0.42); a1.set_xlabel("Test R\u00b2 (same 639 held-out counties as the report)"); a1.set_title("RQ1 ablation: what each change contributes")
cvm = [d["cv5_report_rf"]["mean"], d["cv5_final"]["mean"], pt["pooled_cv5"]["mean"]]; cvs = [d["cv5_report_rf"]["sd"], d["cv5_final"]["sd"], pt["pooled_cv5"]["sd"]]
a2.bar(["Report RF", "Tuned\nXGBoost", "XGBoost,\npooled target"], cvm, yerr=cvs, capsize=6, color=["#B0B7C0", "#1E2761", "#9AA5B1"], width=0.6)
for i, v in enumerate(cvm): a2.text(i, v + cvs[i] + 0.012, f"{v:.3f}", ha="center")
a2.set_ylim(0, 0.5); a2.set_ylabel("5-fold CV R\u00b2 (mean \u00b1 SD)"); a2.set_title("Robustness: all 3,193 counties, 5 folds")
plt.tight_layout(); plt.savefig("figures/fig15_rq1_improvement_ablation.png", dpi=200, bbox_inches="tight"); plt.close(); print("fig15 saved")
