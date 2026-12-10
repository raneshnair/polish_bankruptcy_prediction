# Polish Companies Bankruptcy Prediction

Predicting corporate bankruptcy from financial ratios using the UCI [Polish Companies Bankruptcy dataset](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data), with SHAP-based explainability on the best-performing model. Built as a team project for the "Data Science in Finance" course at Hochschule Fulda.

## Team contribution

This was a two-person project. Attribution, so the work here is represented accurately:

- **Ranesh Nair Anil (this repo's author):** data preprocessing, Logistic Regression and Random Forest models (notebook in this repo).
- **Sarang Pratap Chamola:** XGBoost and CatBoost models.
- **Both:** SHAP analysis on the best-performing model (XGBoost), conducted collaboratively.

The full co-authored report (`report/Bankruptcy_Prediction_in_Poland_report.pdf`) covers all four models and the SHAP analysis in detail. The notebook in this repo covers the Logistic Regression and Random Forest portion specifically.

## Problem

Early identification of companies at risk of bankruptcy helps banks, investors, and regulators make informed decisions before it's too late. The goal: predict whether a Polish company will go bankrupt using financial ratios reported in its statements.

## Dataset

- Source: [UCI Machine Learning Repository, dataset #365](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data), originally collected via the Emerging Markets Information Service (EMIS).
- ~43,400 company-year records, 65 financial ratio features (liquidity, profitability, debt, efficiency ratios) plus a binary bankruptcy label.
- Companies observed 2000-2013; highly imbalanced — only ~4.8% of records are bankrupt.
- The raw CSV (~20MB) is not committed to this repo — see `data/README.md` for download instructions.

## Methodology

1. **Preprocessing:** dropped 3 features with high missingness and little relation to the target; median imputation for remaining missing values; 85/15 train/test split; `StandardScaler` for feature scaling.
2. **Class imbalance:** applied SMOTE to the training set only, balancing it to ~35k samples per class.
3. **Modeling:** Logistic Regression and Random Forest (this notebook); XGBoost and CatBoost (teammate's notebook, see report).
4. **Evaluation:** given the severe class imbalance, accuracy alone is misleading — results are reported with precision/recall/F1 for the bankrupt class specifically, plus AUC.
5. **Explainability:** SHAP analysis on the final chosen model (XGBoost) to identify which financial ratios actually drive predictions.

## Results

From the final model comparison (see report for full breakdown by class):

| Model | AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| Logistic Regression | 0.74 | 0.39 | 0.10 | 0.64 |
| Random Forest | 0.85 | 0.33 | 0.31 | 0.40 |
| XGBoost | **0.93** | **0.57** | 0.63 | 0.52 |
| CatBoost | 0.92 | 0.57 | 0.44 | 0.60 |

XGBoost was selected as the final model (highest AUC, strong precision) and used as the basis for the SHAP analysis.

**SHAP findings:** the top drivers of the XGBoost model's predictions were efficiency/liquidity ratios — `sales/receivables`, `(receivables × 365)/sales` (days sales outstanding), the quick ratio `(current assets - inventory)/short-term liabilities`, and inventory turnover ratios. Notably, `retained earnings/total assets` — one of the five components of the classic 1968 Altman Z-score — also ranked highly, suggesting the model independently rediscovered a signal that's been used in credit risk scoring for over 50 years.

## Repo structure

```
notebooks/   Logistic Regression + Random Forest notebook
report/      Full co-authored report (PDF) and project slides (PDF)
data/        Dataset download instructions (raw CSV not committed)
```

## Running it

```bash
pip install -r requirements.txt
```

Download the dataset per `data/README.md`, then open `notebooks/polish_bankruptcy_prediction.ipynb`.

## Limitations

- The dataset only covers Polish companies from 2000-2013 — findings may not generalize to other markets or time periods.
- SMOTE addresses class imbalance in training but the bankrupt class still has materially lower precision across all models, meaning false positives remain common.
- This is a coursework project for learning/portfolio purposes, not a production credit-risk model.
