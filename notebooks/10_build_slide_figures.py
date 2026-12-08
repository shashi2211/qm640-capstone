"""Slide-friendly figures: landscape workflow diagram and top-10 RQ1 importance (large fonts)."""
import json, textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
plt.rcParams.update({"font.family": "DejaVu Sans"})
C = {"data": "#DCE9F5", "prep": "#E8F0DC", "feat": "#FBEFD5", "model": "#F5DCDC", "eval": "#E4E4F2", "deploy": "#E0D5EC"}
fig, ax = plt.subplots(figsize=(13, 6.4)); ax.set_xlim(0, 13); ax.set_ylim(0.2, 6.25); ax.axis("off")
def box(x, y, w, h, t, d, col, wrap=22):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=col, ec="#333", lw=1.3))
    ax.text(x + w/2, y + h - 0.15, t, ha="center", va="top", fontsize=13.5, fontweight="bold")
    ax.text(x + w/2, y + h - 0.62, "\n".join(textwrap.wrap(d, wrap)), ha="center", va="top", fontsize=12.5, linespacing=1.25)
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18, color="#333", lw=1.6))
top = [("1. DATA", "CMS GV, DME Supplier, Referring Provider + ACS (2024)", "data"), ("2. PREPROCESSING", "Missing codes, IQR capping, leakage screen, SQLite", "prep"),
       ("3. EDA", "Statistics, correlations, target reliability", "prep"), ("4. FEATURE ENG.", "One-hot state, care intensity, scaling in folds", "feat")]
for i, (t, d, k) in enumerate(top):
    box(0.2 + i * 3.2, 4.2, 2.8, 1.85, t, d, C[k])
    if i < 3: arr(3.0 + i * 3.2, 5.12, 3.4 + i * 3.2, 5.12)
mods = [("RQ1", "Tuned XGBoost (best)"), ("RQ2", "ANOVA + K-means"), ("RQ3", "IQR + Isolation Forest"), ("RQ4", "HHI + adjusted OLS")]
for i, (t, d) in enumerate(mods):
    y = 2.8 - i * 0.74
    ax.add_patch(FancyBboxPatch((0.2, y), 3.9, 0.6, boxstyle="round,pad=0.03", fc=C["model"], ec="#333", lw=1.2))
    ax.text(0.35, y + 0.30, f"{t}", va="center", fontsize=13, fontweight="bold"); ax.text(1.0, y + 0.30, d, va="center", fontsize=12.5)
ax.add_patch(FancyBboxPatch((0.08, 0.5), 4.15, 3.32, boxstyle="round,pad=0.02", fc="none", ec="#B03A2E", lw=1.4, ls="--"))
ax.text(2.15, 3.62, "5. MODEL (one track per RQ)", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#B03A2E")
ax.add_patch(FancyArrowPatch((10.8, 4.2), (10.8, 3.98), arrowstyle="-", color="#333", lw=1.6)); ax.add_patch(FancyArrowPatch((10.8, 3.98), (2.15, 3.98), arrowstyle="-", color="#333", lw=1.6))
arr(2.15, 3.98, 2.15, 3.84)
box(5.0, 0.85, 3.4, 2.1, "6. EVALUATION", "80/20 + 5-fold CV; R\u00b2, RMSE, MAE vs. baseline; F, \u03b7\u00b2; Jaccard", C["eval"], 26)
box(9.3, 0.85, 3.4, 2.1, "7. DEPLOYMENT", "Batch scoring \u2192 SQLite \u2192 audit dashboard", C["deploy"], 24)
arr(4.25, 1.9, 4.95, 1.9); arr(8.45, 1.9, 9.25, 1.9)
ax.legend(handles=[Patch(fc=C[k], ec="#333", label=l) for k, l in [("data", "Data"), ("prep", "Preparation & EDA"), ("feat", "Feature engineering"), ("model", "Modeling"), ("eval", "Evaluation"), ("deploy", "Deployment")]],
          loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=6, fontsize=11.5, frameon=False)
plt.savefig("final/workflow_diagram_slide.png", dpi=200, bbox_inches="tight"); plt.close()
rank = pd.Series(json.load(open("results/rq1_feature_selection.json"))["rank"]).sort_values(ascending=False).head(10)[::-1]
nice = {"HH_EPISODES_PER_1000_BENES": "Home health /1,000", "EM_EVNTS_PER_1000_BENES": "E&M visits /1,000", "state": "State", "OP_VISITS_PER_1000_BENES": "Outpatient /1,000",
        "suppliers_per_10k": "Suppliers /10,000", "ER_VISITS_PER_1000_BENES": "ER visits /1,000", "HOSPC_CVRD_STAYS_PER_1000_BENES": "Hospice /1,000",
        "median_hh_income": "Median income", "log_ffs_benes": "County size", "AMBLNC_EVNTS_PER_1000_BENES": "Ambulance /1,000"}
fig, ax = plt.subplots(figsize=(6.4, 4.4))
cols = ["#C9733A" if i == "state" else ("#8FA3B8" if i in ("suppliers_per_10k", "median_hh_income", "log_ffs_benes") else "#1E2761") for i in rank.index]
ax.barh([nice[i] for i in rank.index], rank.values, color=cols); ax.tick_params(labelsize=12)
ax.set_xlabel("Drop in CV R\u00b2 when shuffled", fontsize=12); ax.set_title("Top 10 predictors, tuned XGBoost", fontsize=14)
ax.legend(handles=[Patch(color="#1E2761", label="Care intensity"), Patch(color="#C9733A", label="State"), Patch(color="#8FA3B8", label="Supply / economic")], fontsize=11, loc="lower right")
plt.tight_layout(); plt.savefig("figures/fig19b_importance_top10_slide.png", dpi=200); print("saved")
