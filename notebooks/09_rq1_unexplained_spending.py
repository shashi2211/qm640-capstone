"""Deployment use of RQ1: out-of-fold (5-fold) predictions for every county; counties whose actual
spending most exceeds the model-predicted level are 'unexplained high spending' audit candidates."""
import json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
import xgboost as xgb
warnings.filterwarnings("ignore")
exec(open("notebooks/03_rq1_model_improvement.py").read().split("rf_report = lambda")[0])
PX = {k: (int(v) if k in ("n_estimators", "max_depth", "min_child_weight") else float(v)) for k, v in json.load(open("results/rq1_improvement_partial.json"))["xgb_best_params"].items()}
ALL_NUM = BASE_NUM + STRUCT_NUM + INTENSITY_NUM
pipe = Pipeline([("pre", ColumnTransformer([("num", SimpleImputer(strategy="median"), ALL_NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), ["state"])])),
                 ("m", xgb.XGBRegressor(**PX, random_state=SEED, n_jobs=-1, tree_method="hist"))])
oof = cross_val_predict(pipe, county[ALL_NUM + ["state"]], y, cv=KFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
county["predicted"], county["excess"] = oof, y - oof
thr = county["excess"].quantile(0.95)
flag = county[county["excess"] >= thr].copy()
flag["ffs"] = pd.to_numeric(flag["BENES_OM_CNT"], errors="coerce")
OUT = {"n_flagged": int(len(flag)), "excess_threshold": round(float(thr), 2), "mean_excess": round(float(flag["excess"].mean()), 2),
       "flagged_ffs_benes": int(flag["ffs"].sum()), "top_states": flag["state"].value_counts().head(5).to_dict(),
       "by_region": flag["census_region"].value_counts().to_dict(), "excess_dollars_total": round(float((flag["excess"] * flag["ffs"]).sum()), 0)}
county[["BENE_GEO_DESC", "state", "census_region", y_col, "predicted", "excess"]].sort_values("excess", ascending=False).to_csv("results/rq1_unexplained_spending_ranking.csv", index=False)
print(OUT); json.dump(OUT, open("results/rq1_unexplained.json", "w"), indent=2)
