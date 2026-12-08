"""Builds final/workflow_diagram.png (Figure 6). Large fonts so text stays legible at ~5 in print width."""
import textwrap, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
plt.rcParams.update({"font.family": "DejaVu Sans"})
C = {"data": "#DCE9F5", "prep": "#E8F0DC", "feat": "#FBEFD5", "model": "#F5DCDC", "eval": "#E4E4F2", "deploy": "#E0D5EC"}
fig, ax = plt.subplots(figsize=(9, 13.6)); ax.set_xlim(0, 10); ax.set_ylim(-1.6, 17.6); ax.axis("off")
def box(x, y, w, h, title, detail, col, wrap=58, ts=16, ds=13.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=col, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=ts, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.68, "\n".join(textwrap.wrap(detail, wrap)), ha="center", va="top", fontsize=ds, linespacing=1.3)
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color="#333", lw=1.4))
W = dict(x=0.3, w=9.4, h=1.55)
box(W["x"], 15.75, W["w"], W["h"], "1. DATA", "CMS Geographic Variation, DME Supplier, DME Referring Provider files (2024) + Census ACS 5-Year", C["data"])
box(W["x"], 13.6, W["w"], W["h"], "2. PREPROCESSING", "Suppression & sentinel codes to missing; IQR capping; de-duplication; leakage screen; SQLite load", C["prep"])
box(W["x"], 11.45, W["w"], W["h"], "3. EDA", "Descriptive statistics, regional breakdowns, correlations, target reliability", C["prep"])
box(W["x"], 9.3, W["w"], W["h"], "4. FEATURE ENGINEERING", "One-hot state/region; care-intensity rates; supplier density; scaling and imputation fit on training folds", C["feat"])
mb = [(0.1, "RQ1", "Tuned XGBoost (best); OLS, RF, LightGBM"), (2.6, "RQ2", "ANOVA + K-means"), (5.1, "RQ3", "IQR + Isolation Forest"), (7.6, "RQ4", "HHI + adjusted OLS")]
for x, t, d in mb: box(x, 6.2, 2.35, 2.55, "5. " + t, d, C["model"], 14, 15, 13)
box(W["x"], 4.3, W["w"], W["h"], "6. EVALUATION", "80/20 hold-out + 5-fold CV; R\u00b2, RMSE, MAE vs. baseline; F, \u03b7\u00b2; Jaccard; HHI bands", C["eval"])
box(W["x"], 2.15, W["w"], W["h"], "7. DEPLOYMENT", "Scheduled batch scoring \u2192 SQLite \u2192 program-integrity dashboard", C["deploy"])
for y1, y2 in [(15.75, 15.15), (13.6, 13.0), (11.45, 10.85)]: arr(5, y1, 5, y2)
for x in (1.275, 3.775, 6.275, 8.775): arr(x, 9.3, x, 8.75); arr(x, 6.2, x, 5.85)
arr(5, 4.3, 5, 3.7)
ax.legend(handles=[Patch(fc=C[k], ec="#333", label=l) for k, l in [("data", "Data acquisition"), ("prep", "Preparation & EDA"), ("feat", "Feature engineering"),
          ("model", "Modeling (one track per RQ)"), ("eval", "Evaluation"), ("deploy", "Deployment")]],
          loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=13, frameon=True, title="Legend: stage type", title_fontsize=14)
plt.savefig("final/workflow_diagram.png", dpi=220, bbox_inches="tight"); print("saved")
