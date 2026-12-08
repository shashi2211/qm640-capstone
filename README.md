# QM640 Capstone: Explaining Variation in Medicare DME Spending

Shashi Shekhar | Walsh College | QM640 Data Analytics Capstone | Mentor: Smitraj Raut

A reproducible statistical and machine learning pipeline on complete public CMS and Census data
(3,193 counties, 56,562 DME suppliers, 393 state x product-category markets, 2024).

## Headline results
| RQ | Method | Result |
|---|---|---|
| RQ1 drivers of county DME spending | Baseline, OLS, ridge, RF, LightGBM, tuned XGBoost | XGBoost best: test R2 .317 (CV .372), RMSE 17.4% below baseline |
| RQ2 regional disparities | One-way ANOVA, K-means | Utilization F = 55.39, access F = 380.81, both p < .001 |
| RQ3 supplier billing outliers | IQR rule, Isolation Forest | 3.5% flagged; flagged suppliers serve higher-risk beneficiaries |
| RQ4 market concentration | HHI, cluster-robust OLS | 85.5% of state markets unconcentrated; HHI not associated with spending (p = .98) |

## Repository structure
```
data/raw/                 complete source files, split into <25 MB parts (no rows removed)
  geographic_variation_full_part_*.csv                          (3 parts)  used
  Medicare_DME_Devices_Supplies_by_Supplier_2024_part_*.csv      (2 parts)  used
  Medicare_DME_Devices_Supplies_by_Referring_Provider_and_Service_2024_part_*.csv (27 parts) used
  acs5_2023_county.csv                                                     used
  Medicare_GV_by_National_State_County_2024_part_*.csv  duplicate copy of the GV file, NOT used (safe to delete)
data/clean_county_geographic.csv, county_with_cluster.csv     committed outputs
data/clean_supplier.csv, data/qm640_capstone.db                regenerated locally (over 25 MB)
notebooks/                00-10 pipeline scripts (run in order)
figures/, final/          all report and slide figures
results/                  every statistic cited in the report (JSON) and the county ranking (CSV)
```

## Reproduce everything (about 7 minutes on one CPU core; no GPU)
```
git clone https://github.com/shashi2211/qm640-capstone.git
cd qm640-capstone
python -m venv .venv && source .venv/bin/activate     # Python 3.12
pip install -r requirements.txt
python notebooks/00_master_pipeline_full.py       # clean, merge ACS, build SQLite (Tables 2-4)
python notebooks/01_modeling_pipeline_full.py     # EDA figures, RQ2-RQ4 descriptive models
python notebooks/02_build_workflow_diagram.py     # Figure 6
python notebooks/03_rq1_model_improvement.py      # RQ1 ablation + hyperparameter search (~4 min)
python notebooks/04_rq1_ceiling_diagnostics.py    # target reliability, CV robustness
python notebooks/05_rq1_pooled_target.py          # pooled 2022-24 sensitivity
python notebooks/06_rq1_feature_selection.py      # leakage-safe feature reduction test
python notebooks/07_rq1_final_models.py           # final RQ1 comparison, OLS tests (Table 10)
python notebooks/08_rq4_adjusted_regression.py    # RQ4 hypothesis test
python notebooks/09_rq1_unexplained_spending.py   # county ranking for the use case
python notebooks/10_build_slide_figures.py        # presentation figures
```
All scripts use paths relative to the repository root. Leakage controls: no total-spending,
DME_*, or spending-share columns are used as predictors; imputation, scaling, and encoding are
fitted inside training folds; the 20% test set (random_state = 42) is used once.

## Cleanup note
The older `companion/` folder (figs.py, run03.py, figs2.py, run04.py) is superseded by the
scripts above and should be deleted.
