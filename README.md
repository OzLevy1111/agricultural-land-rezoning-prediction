# Predicting Planning Progress of Residential Land in Israel

Course project – Data Mining 2026.

Israel's housing supply depends on state land, much of it agricultural, moving through the statutory planning process: from **threshold conditions** (תנאי סף), through **deposit** for public objections (הפקדה), to an **approved plan in force** (תוקף). This project uses the Israel Land Authority's (RMI) residential planning inventory to ask:

> **Given a plan's characteristics and the settlement it is located in, can we predict whether it has reached approval?**

The project has two parts:
1. **Classification:** an end-to-end pipeline comparing at least 5 models to predict the planning stage.
2. **Unsupervised analysis:** at least 3 clustering models, to find groups of plans and settlements with similar planning profiles.

---

## Data

All data comes from [data.gov.il](https://data.gov.il).

| Dataset | Publisher | Role | Rows |
|---|---|---|---|
| [מלאי תכנוני למגורים](https://data.gov.il/dataset/housingunits-planning-inventory) – residential planning inventory | Israel Land Authority (RMI) | **Main dataset.** One row per plan; target = planning stage | 1,112 |
| [יישובים בישראל – קובץ היישובים 2018](https://data.gov.il/dataset/localities-in-israel) | Central Bureau of Statistics (CBS) | Settlement features: district, population, religion, settlement type, coordinates, altitude… | 1,482 |
| [התקדמות הבנייה](https://data.gov.il/dataset/hitkadmuthabnia) | Ministry of Construction & Housing (MoCH) | Construction activity per settlement | 10,371 |
| [אשכול חברתי-כלכלי 2019](https://data.gov.il/dataset/social_economic_cluster) | National Digital Agency (from CBS) | Socio-economic cluster of localities inside regional councils | 995 |
| [מאגר נתוני יסוד – לפי רשות ואשכול](https://data.gov.il/dataset/applying-to-social-services-departments) | Ministry of Welfare | Socio-economic cluster and welfare recipients per local authority | 2,552 |

The inventory is a snapshot from **February 2018**.

### Target

| Stage | Hebrew | Plans |
|---|---|---|
| approved | תוקף | 940 |
| threshold | תנאי סף | 111 |
| deposit | הפקדה | 61 |

The main target is binary, `is_approved` (approved vs. still in process). The 3-class `stage` is kept for a secondary experiment. The classes are imbalanced (85% approved), so models are evaluated with F1, PR-AUC and ROC-AUC rather than accuracy.

### Data leakage – columns that must not be used as features

The three date columns almost fully determine the stage: 99.3% of approved plans have an approval date, and no other plan does. The RMI link column has the same problem: all 108 plans without a link are not approved. These columns are listed in `LEAKY_COLS` in `src/01_load_clean.py` and are kept for EDA only.

---

## Pipeline

```
data/raw/rmi_planning_inventory_2018.xls
        │
        ▼  src/01_load_clean.py
data/processed/plans_clean.csv          ← cleaned plans, targets, plan-level features
        │
        │  src/02_download_enrichment.py  → data/raw/*.csv  (data.gov.il API)
        ▼  src/03_merge.py
data/processed/plans_enriched.csv       ← 1,112 plans × 54 columns
```

**How the enrichment is joined (`03_merge.py`):**
- **Plans on a single settlement** are joined to the CBS file on the settlement code (99.8% match).
- **Plans on a regional council** (code `99xx` = 9900 + CBS council code, 277 plans) get features aggregated over all localities in that council: population is summed, coordinates are population-weighted, and settlement types become shares (for example, share of kibbutzim).
- **Construction progress** has settlement names only. They are mapped to CBS codes by normalized name plus an alias table. Only projects contracted **before the snapshot date** are used, to avoid leaking future information.
- **Socio-economic cluster:** authorities are fuzzy-matched by name, and every match was checked by hand (see `data/processed/match_report_authorities.csv`). Year 2017 is used, the last full year before the snapshot.

### Main features

| Group | Features |
|---|---|
| Plan | housing units (log), developer, plan-number prefix, ותמ"ל plan, keywords in the plan name (expansion, neighborhood, compound…) |
| Settlement (CBS) | district, sub-district, natural region, municipal type, population (log), share Arab population, founding year, coordinates (x, y), altitude, urban / moshav / kibbutz, metropolitan area, number of localities |
| Socio-economic | socio-economic cluster, welfare recipients per capita |
| Construction (MoCH) | buildings, housing units, sites, mean floors, share of "מחיר למשתכן" projects, first project year |

---

## Repository structure

```
├── data/
│   ├── raw/          # original files from data.gov.il
│   └── processed/    # outputs of the pipeline
├── src/              # pipeline scripts, run in order
├── figures/          # plots and outputs
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt

python src/01_load_clean.py            # clean the RMI inventory
python src/02_download_enrichment.py   # download enrichment data (already in data/raw)
python src/03_merge.py                 # build data/processed/plans_enriched.csv
python src/04_eda.py                   # exploratory analysis -> figures/eda/
```

Requires Python 3.10+. Step 2 needs an internet connection; its outputs are already committed, so it can be skipped.

---

## Status

- [x] Data loading, cleaning and leakage analysis
- [x] Enrichment and joins
- [x] Exploratory data analysis
- [ ] Preprocessing (encoding, scaling, class imbalance)
- [ ] Classification: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, SVM
- [ ] Clustering: K-Means, Agglomerative, DBSCAN / GMM
- [ ] Final report

## Team

- Oz Levy
- Idan Vider
