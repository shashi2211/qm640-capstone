"""
RQ4 inferential test: is market concentration (HHI) associated with higher DME spending?
Unit: state x DME product category (RBCS) market. Outcome: log(category DME payment per Original
Medicare beneficiary in the state). Predictor of interest: referring-provider HHI (per 1,000 points).
Controls: 6 category indicators, 8 core state covariates (beneficiary-weighted county means),
3 region indicators -> k = 18. OLS with cluster-robust standard errors by state.
Secondary (exploratory, n = states): Spearman correlation of state supplier HHI with supplier density.
"""
import glob, json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
warnings.filterwarnings("ignore")
RAW, DATA = "data/raw/", "data/"
county = pd.read_csv(DATA + "clean_county_geographic.csv", low_memory=False)
county["w"] = pd.to_numeric(county["BENES_OM_CNT"].astype(str).str.replace("*", "", regex=False), errors="coerce").fillna(0)
core = ["BENE_AVG_AGE", "BENE_DUAL_PCT", "BENE_FEML_PCT", "BENE_RACE_BLACK_PCT", "BENE_RACE_HSPNC_PCT", "median_hh_income", "poverty_rate", "suppliers_per_10k"]
st = county.groupby("state").apply(lambda g: pd.Series({**{c: np.average(g[c], weights=g["w"] + 1e-9) for c in core},
                                                        "ffs_benes": g["w"].sum(), "region": g["census_region"].iloc[0]})).reset_index()
ref = pd.concat([pd.read_csv(f, usecols=["Rfrg_Prvdr_State_Abrvtn", "RBCS_Desc", "Tot_Suplr_Clms", "Avg_Suplr_Mdcr_Pymt_Amt"], low_memory=False)
                 for f in sorted(glob.glob(RAW + "Medicare_DME_Devices_Supplies_by_Referring_Provider_and_Service_2024_part_*.csv"))])
ref = ref[ref["RBCS_Desc"].str.startswith("DME-", na=False)].copy()
ref["pay"] = ref["Avg_Suplr_Mdcr_Pymt_Amt"] * ref["Tot_Suplr_Clms"]
cells = []
for (s, cat), g in ref.groupby(["Rfrg_Prvdr_State_Abrvtn", "RBCS_Desc"]):
    tot = g["pay"].sum()
    if tot <= 0 or len(g) < 2: continue
    cells.append({"state": s, "category": cat, "hhi": ((g["pay"] / tot * 100) ** 2).sum(), "pay": tot})
cells = pd.DataFrame(cells).merge(st, on="state", how="inner")
cells["spend_per_bene"] = cells["pay"] / cells["ffs_benes"]
cells = cells[cells["spend_per_bene"] > 0].copy()
cells["log_spend"] = np.log(cells["spend_per_bene"]); cells["hhi_1000"] = cells["hhi"] / 1000
X = pd.get_dummies(cells[["hhi_1000"] + core + ["category", "region"]], columns=["category", "region"], drop_first=True, dtype=float)
Xz = X.copy(); Xz[core] = (Xz[core] - Xz[core].mean()) / Xz[core].std()
m = sm.OLS(cells["log_spend"], sm.add_constant(Xz)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(cells["state"])[0]})
b, se, p = m.params["hhi_1000"], m.bse["hhi_1000"], m.pvalues["hhi_1000"]
ci = m.conf_int().loc["hhi_1000"].tolist()
OUT = {"n_cells": int(len(cells)), "n_states": int(cells["state"].nunique()), "k_predictors": int(X.shape[1]),
       "beta_hhi_per_1000": round(b, 4), "se_cluster": round(se, 4), "t": round(b / se, 2), "p": float(p),
       "ci95": [round(v, 4) for v in ci], "pct_change_per_1000_hhi": round((np.exp(b) - 1) * 100, 1),
       "r2": round(m.rsquared, 3), "adj_r2": round(m.rsquared_adj, 3)}
print("RQ4 adjusted model:", OUT)
# exploratory state-level association with supplier availability
sup = pd.read_csv(DATA + "clean_supplier.csv", usecols=["Suplr_Prvdr_State_Abrvtn", "DME_Suplr_Mdcr_Pymt_Amt"], low_memory=False)
hs = sup.groupby("Suplr_Prvdr_State_Abrvtn").apply(lambda g: ((g["DME_Suplr_Mdcr_Pymt_Amt"] / g["DME_Suplr_Mdcr_Pymt_Amt"].sum() * 100) ** 2).sum()).rename("hhi").reset_index().rename(columns={"Suplr_Prvdr_State_Abrvtn": "state"})
hs = hs.merge(st[["state", "suppliers_per_10k"]], on="state")
rho, prho = stats.spearmanr(hs["hhi"], hs["suppliers_per_10k"])
OUT["access_spearman"] = {"n_states": int(len(hs)), "rho": round(rho, 3), "p": round(prho, 4)}
print("Exploratory: state supplier HHI vs suppliers per 10k:", OUT["access_spearman"])
json.dump(OUT, open("results/rq4_adjusted.json", "w"), indent=2)
