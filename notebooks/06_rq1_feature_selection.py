"""
Does removing low-contribution features improve RQ1? (mentor follow-up)
Leakage-safe: feature importance is computed ONLY on the 80% training data, via 5-fold CV
(fit on 4 folds, permutation importance on the 5th). The number of features k is chosen by
training-CV R^2. The 20% test set is used only to report the final numbers.
"""
import json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
warnings.filterwarnings("ignore")
exec(open("notebooks/03_rq1_model_improvement.py").read().split("rf_report = lambda")[0])
P = json.load(open("results/rq1_improvement_partial.json"))["xgb_best_params"]
P = {k: (int(v) if k in ("n_estimators", "max_depth", "min_child_weight") else float(v)) for k, v in P.items()}
POOL = BASE_NUM + STRUCT_NUM + INTENSITY_NUM + ["state"]

def pipe(feats, kind="xgb"):
    num = [f for f in feats if f != "state"]; cat = [f for f in feats if f == "state"]
    tr = [("num", Pipeline([("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if kind == "ols" else [])), num)]
    if cat: tr.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
    m = xgb.XGBRegressor(**P, random_state=SEED, n_jobs=-1, tree_method="hist") if kind == "xgb" else LinearRegression()
    return Pipeline([("pre", ColumnTransformer(tr)), ("m", m)])

Xtv = county[POOL].iloc[idx_trainval].reset_index(drop=True); ytv = y[idx_trainval]
Xte = county[POOL].iloc[idx_test]; yte = y[idx_test]
kf = KFold(5, shuffle=True, random_state=SEED)

# 1) importance ranking from training data only
imps = []
for f, (a, b) in enumerate(kf.split(Xtv)):
    m = pipe(POOL).fit(Xtv.iloc[a], ytv[a])
    pi = permutation_importance(m, Xtv.iloc[b], ytv[b], n_repeats=5, random_state=SEED, scoring="r2", n_jobs=-1)
    imps.append(pi.importances_mean)
rank = pd.Series(np.mean(imps, axis=0), index=POOL).sort_values(ascending=False)
print("Training-only importance (mean drop in CV R2 when shuffled):"); print(rank.round(4).to_string())

# 2) keep top-k, choose k by training CV, report test
rows = []
for k in [3, 5, 8, 10, 12, 15, 18, len(POOL)]:
    feats = list(rank.index[:k])
    for kind in ("xgb", "ols"):
        cv = cross_val_score(pipe(feats, kind), Xtv, ytv, cv=kf, scoring="r2", n_jobs=-1).mean()
        mdl = pipe(feats, kind).fit(Xtv, ytv); pr = mdl.predict(Xte)
        rows.append({"model": kind, "k": k, "train_cv_r2": round(cv, 3), "test_r2": round(r2_score(yte, pr), 3),
                     "test_rmse": round(float(np.sqrt(mean_squared_error(yte, pr))), 2)})
# 3) "drop only the non-contributors" variant: remove features with importance <= 0
pos = list(rank[rank > 0].index)
for kind in ("xgb", "ols"):
    cv = cross_val_score(pipe(pos, kind), Xtv, ytv, cv=kf, scoring="r2", n_jobs=-1).mean()
    pr = pipe(pos, kind).fit(Xtv, ytv).predict(Xte)
    rows.append({"model": kind, "k": f"{len(pos)} (drop importance<=0)", "train_cv_r2": round(cv, 3), "test_r2": round(r2_score(yte, pr), 3),
                 "test_rmse": round(float(np.sqrt(mean_squared_error(yte, pr))), 2)})
res = pd.DataFrame(rows)
print("\n", res.to_string(index=False))
best = res[res.model == "xgb"].sort_values("train_cv_r2", ascending=False).iloc[0]
print("\nk chosen by training CV (XGBoost):", best.to_dict())
json.dump({"rank": rank.round(4).to_dict(), "results": rows, "chosen": {k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in best.to_dict().items()}},
          open("results/rq1_feature_selection.json", "w"), indent=2, default=str)

# ---- Figure: feature reduction curve (report Figure 9) ----
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = [x for x in rows if isinstance(x["k"], int)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(7.5, 4))
for kind, col, lab in [("xgb", "#1E2761", "XGBoost"), ("ols", "#2E9E8F", "OLS")]:
    s = [x for x in r if x["model"] == kind]
    ax.plot([x["k"] for x in s], [x["train_cv_r2"] for x in s], "-o", color=col, label=f"{lab}: training 5-fold CV R\u00b2")
    ax.plot([x["k"] for x in s], [x["test_r2"] for x in s], "--s", color=col, alpha=.6, label=f"{lab}: test R\u00b2")
ax.axhline(0.230, color="gray", ls=":", label="Original report model (0.230)")
ax.set_xlabel("Number of features kept (ranked by training-only importance)"); ax.set_ylabel("R\u00b2"); ax.set_ylim(0.2, 0.42)
ax.set_title("Removing low-importance features does not raise R\u00b2"); ax.legend(fontsize=8.5, loc="lower right")
plt.tight_layout(); plt.savefig("figures/fig16_rq1_feature_selection.png", dpi=200); plt.close(); print("fig16 saved")
