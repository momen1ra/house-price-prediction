# End-to-End Machine Learning System: King County House Prices

**Benha University — Faculty of Computers & Artificial Intelligence — Data Science Group Project**

A complete, reproducible machine learning system built on the King County house sales dataset (21,613 rows × 21 columns before cleaning) that supports **regression**, **classification** and **clustering**, and delivers a working **Streamlit** application for end users.

---

## 1. Project Overview

| Task | Target | Models |
|---|---|---|
| Regression | House sale price (USD) | Linear Regression, Decision Tree, AdaBoost (+ tuned tree) |
| Classification | Price band: Low / Medium / High (training quantiles) | Logistic Regression, Decision Tree, AdaBoost |
| Clustering | Property segments (target excluded from inputs) | K-Means++ (random vs k-means++ studied), Hierarchical (agglomerative) |

**Intended users:** real-estate agents, buyers, sellers and analysts who need instant price estimates, price-band classification and market segmentation without writing code.

**Predicted decision time:** at listing time — only features available when a property is advertised (size, location, grade, condition, age, …) are used. Target columns (`price`, `price_per_sqft`) and post-outcome columns are excluded from the inputs to prevent leakage.

---

## 2. Dataset

- **Source:** King County House Sales (GitHub mirror: [`46n/king-county-house-sales-analysis`](https://github.com/46n/king-county-house-sales-analysis), file `data/housing.csv`; originally the Kaggle *King County House Sales* dataset).
- **Access:** the notebook clones the repository automatically on first run (or it is already present in this folder).
- **Contents:** 21,613 sales records, 21 columns — numerical (size, price drivers, coordinates) and categorical (`zipcode`), with genuine preprocessing issues (invalid records, duplicates, outliers, inconsistent types).
- **License / conditions:** publicly available educational dataset; respect the upstream repository license. Not confidential data.
- **Feature meanings and targets:** documented in the notebook (markdown sections and EDA questions).
- **Limitations:** single region (King County, WA) and time window (2014–2015); prices are nominal; no macro-economic features.

---

## 3. Repository Structure

```
.
├── House_Price_Project.ipynb        # main notebook (executed, no errors)
├── app.py                           # Streamlit application (written by the notebook)
├── house_price_models.pkl           # trained models + preprocessing pipelines
├── app_data.pkl                     # evaluation data and tables used by the app
├── predictions.db                   # SQLite database of stored predictions
├── sample_input.csv                 # clean sample input (20 rows) for batch prediction
├── sample_input_issues.csv          # messy sample: reordered columns, invalid/missing values, unknown zipcode
├── sample_input_missing_column.csv  # sample missing a column (demonstrates the error message)
├── RUN_ALL.bat                      # re-runs the whole notebook end to end
├── requirements.txt                 # Python dependencies
└── tools/
    ├── build_final.py               # assembles the final notebook
    └── verify_final.py              # automated checks (errors, comments, requirements)
```

---

## 4. Environment Setup

Requires **Python 3.12+** (tested on Windows).

```powershell
git clone <your-repository-url>
cd <repository-folder>
python -m pip install -r requirements.txt
```

---

## 5. Training (reproduce the notebook)

Either open `House_Price_Project.ipynb` in VS Code / Jupyter and **Run All**, or run headless:

```powershell
RUN_ALL.bat
```

which executes:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace House_Price_Project.ipynb
```

The run finishes with `Models Saved Successfully!`, `Application Data Saved!` and refreshes `house_price_models.pkl`, `app_data.pkl` and `predictions.db`. Random seeds are fixed (`random_state=42`) for reproducibility.

**Evaluation protocol**

- Independent **20% test set**, untouched until final evaluation.
- **Five-fold cross-validation** on training data for model selection (`CV RMSE` for regression, weighted `CV F1` for classification) — models are never selected on test results.
- All preprocessing (imputation, scaling, encoding) lives inside `Pipeline` + `ColumnTransformer` fitted on training data only.

---

## 6. Running the Application

```powershell
streamlit run app.py --server.headless true
```

Open **http://localhost:8501**.

| Page | Contents |
|---|---|
| Home | Project overview, dataset statistics, charts, key insights, analytical questions |
| Price Prediction | Manual form entry, model selection (regression + classification), validation warnings, price, class probabilities, **dynamic threshold slider** (precision / recall / F1 / specificity / confusion matrix) |
| Batch Prediction | CSV upload, automatic pipeline application, invalid-value handling, cluster assignment, stored to SQLite, CSV export |
| Clustering | Cluster profiles, PCA scatter, assign a new record to a cluster |
| Model Comparison | All experiment tables: E01–E09, encoding, robustness, threshold, model size / inference time |
| Prediction History | SQLite history, aggregate statistics, CSV export |

Saved artifacts are loaded on startup — **no retraining is required**.

**Manual verification performed:** the app starts with HTTP 200, a manual prediction returns a price and category and is stored in `predictions.db`, batch CSVs (including messy ones) are handled with understandable messages.

---

## 7. Experiments (E01–E09)

| Experiment | Comparison | Result (this run) |
|---|---|---|
| E01 Missing values | Drop rows vs mean vs median imputation | Mean imputation |
| E02 Outliers | Retain vs IQR clipping vs removal (IQR & Z-score) | Retain valid observations |
| E03 Scaling | None vs standardization vs min-max (+ before/after stats) | Min-max scaling |
| Encoding | One-hot vs ordinal vs dropping categoricals | One-hot |
| E04 Features | Original vs engineered vs SelectKBest | Engineered features |
| E05 PCA | With vs without (95% variance) | Without PCA |
| E06 Tuning | Default vs tuned tree (RandomizedSearchCV, 5-fold) | depth 12, min_split 20, min_leaf 2 |
| E07 Ensemble | Single tree vs AdaBoost over n_estimators × learning_rate | AdaBoost 50 est., lr 0.1 (beat the tree) |
| E08 Initialization | K-Means random vs k-means++ (5 seeds) | k-means++ |
| E09 Clustering | K-Means++ vs hierarchical (ward/complete/average), same 500-row sample | compared with Silhouette / Davies–Bouldin / Calinski–Harabasz |

---

## 8. Optional Bonus Challenges (3 of 12)

1. **Robustness testing** — test inputs corrupted with missing values, noise and extreme values at 5% / 15% / 30% severity; RMSE degradation reported vs clean inputs (clean RMSE ≈ 170k; noise is far more damaging than missing values).
2. **Dynamic decision threshold** — threshold for the *High* band swept 0.30–0.70 with precision / recall / F1 / specificity / confusion matrix (best F1 = 0.878 at threshold 0.40); the same slider is live in the app.
3. **Database integration (SQLite)** — every manual and batch prediction is stored in `predictions.db` (timestamp, source, model, price, category, input record) with aggregates and history views in the app.

---

## 9. Verification

`tools/verify_final.py` checks the executed notebook automatically: zero error outputs, zero code comments, all cells executed, markdown explanations present, all eight required plot types, all ten analytical questions, ≥5 insights, every experiment E01–E09 present with outputs, tree visualization, specificity / ROC-AUC, model size and inference time, and the three bonus features.

Latest run: **87 cells, 0 errors, 0 comments, all cells executed.**

---

## 10. Study Guide

`House_Price_Study_Guide.pdf` is a 19-page review document generated directly from the executed notebook and saved artifacts. It covers the project overview, dataset, preprocessing methodology, EDA (ten questions, six insights, eleven figures), evaluation protocol, full results tables, experiments E01–E09, the three bonus challenges, the Streamlit application pages and the reproduction steps — everything needed to study or demo the project.
