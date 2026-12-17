# Paisabazaar Credit Score Prediction (ML Capstone Project)

End-to-end Exploratory Data Analysis (EDA), statistical hypothesis testing, feature engineering, and multi-class Machine Learning classification to predict customer creditworthiness (`Poor`, `Standard`, `Good`) on `dataset-2.csv` (**100,000 rows × 28 columns** across **12,500 customers** over 8 months).

## Repository Contents
- `Paisabazaar_Credit_Score_ML_Project.ipynb` — Fully executed Jupyter Notebook following the UBM EDA framework (15+ visualizations), 3 hypothesis tests, feature engineering, and 3 tuned ML pipelines.
- `Paisabazaar_Project_Report.pdf` — Formatted capstone project report summarizing findings, statistics, model benchmarks, explainability, and business recommendations.
- `dataset-2.csv` — Structured customer banking, credit card, debt, and payment-behavior dataset.
- `Paisabazaar.pptx` — Project problem statement & evaluation rubric slides.
- `Video_Presentation_Guide.md` — Structured walkthrough script for the project presentation video.

## Model Benchmark Summary (80:20 Stratified Holdout)
| Model | Stage | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC (OvR) |
|---|---|---|---|---|---|
| Logistic Regression | Baseline | 0.6663 | 0.6407 | 0.6638 | 0.8222 |
| Logistic Regression | Tuned (`C=0.1, balanced`) | 0.6621 | 0.6576 | 0.6650 | 0.8195 |
| HistGradientBoosting | Baseline | 0.7977 | 0.7897 | 0.7980 | 0.9208 |
| HistGradientBoosting | Tuned (`max_leaf=127, lr=0.05`) | 0.8194 | 0.8137 | 0.8196 | 0.9320 |
| Random Forest | Baseline | 0.8369 | 0.8314 | 0.8370 | 0.9408 |
| **Random Forest (Selected)** | **Tuned (`balanced_subsample`)** | **0.8386** | **0.8349** | **0.8388** | **0.9405** |

*Unseen-Customer Check (`StratifiedGroupKFold` grouped by `Customer_ID`):* **69.64% Accuracy**, **0.6759 Macro-F1**.

## Key Predictors
1. `Interest_Rate` & `Outstanding_Debt` (and engineered `Interest_x_Debt`)
2. `Credit_Mix` (`Bad`, `Standard`, `Good`)
3. `Delay_from_due_date` & `Num_of_Delayed_Payment`
4. `Payment_of_Min_Amount`
5. `Credit_History_Age` & `Num_Credit_Inquiries`

## How to Run Locally
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn joblib
```
Open `Paisabazaar_Credit_Score_ML_Project.ipynb` in VS Code or Google Colab and run all cells (the notebook also saves `credit_score_model.joblib` locally on execution).
