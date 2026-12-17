# Video Presentation Guide (6–7 Minutes) — Paisabazaar Credit Score Prediction

> **Why this matters:** According to the project evaluation rubric, **Video Presentation (20%)** and **Fluency & Grammatical Accuracy (5%)** make up **25% of your total score**, and your instructor requires the video to be **longer than 5 minutes** explaining the project (you can record your screen in VS Code walking through `Paisabazaar_Credit_Score_ML_Project.ipynb` and `Paisabazaar_Project_Report.pdf`).

---

## Pre-Recording Checklist (Before You Hit Record)
1. Open VS Code in your `PaisaBazaar Project` folder.
2. Open `Paisabazaar_Credit_Score_ML_Project.ipynb` (all cells and charts are already executed and visible!) and `Paisabazaar_Project_Report.pdf`.
3. All deliverables already include your name (**Kunal Ujawane**) and GitHub link—you're ready to present right away!
4. Keep your pace steady and clear (~130 words per minute = ~800 words for ~6 minutes).

---

## Timestamped Walkthrough Script (~6 Minutes 30 Seconds)

### 0:00 – 0:45 | Introduction & Business Context
> "Hello everyone, my name is Kunal Ujawane. Today I will walk you through my Machine Learning Capstone Project: **Paisabazaar Banking Fraud & Credit Score Classification Analysis**.
>
> Paisabazaar is a financial services marketplace that helps customers discover and apply for loans and credit cards. A crucial part of their business is evaluating customer creditworthiness to approve loans responsibly, reduce default risk, and recommend personalized financial products. In this project, our goal is to build an end-to-end Machine Learning classification system that predicts a customer's `Credit_Score`—categorized as **Poor**, **Standard**, or **Good**—using demographic, banking, debt, and payment-behavior data."

### 0:45 – 1:45 | Dataset Overview & Data Wrangling *(Show Sections 1, 2 & 3 in Notebook)*
> "Let's look at the dataset (`dataset-2.csv`). It contains **100,000 records** and **28 columns**, representing **12,500 unique customers** tracked over **8 consecutive months**, with zero duplicate rows.
>
> When auditing missing values, explicit `NaN` counts were zero, but deeper inspection uncovered **implicit sentinel placeholders**: `Payment_of_Min_Amount` had **12,007 `'NM'` (Not Mentioned)** values—around 12%—which I standardized to `'Unknown'` rather than guessing, and `Type_of_Loan` had `'No Data'` and `'Not Specified'` entries alongside 6,261 multi-loan text combinations.
>
> In Data Wrangling, I parsed `Type_of_Loan` into **8 clean binary loan indicators** such as `Has_Auto_Loan`, `Has_Payday_Loan`, and `Has_Mortgage_Loan`, converted `Credit_History_Age` into years, and engineered domain financial ratios like `Debt_to_Income_Ratio` and `EMI_to_Salary_Ratio`."

### 1:45 – 3:15 | Exploratory Data Analysis — UBM Framework *(Scroll through Charts 1–15)*
> "For EDA, I followed the **UBM Rule—Univariate, Bivariate, and Multivariate analysis**—creating **15 visualizations** across more than five chart types, including bar/donut charts, histograms with KDE, boxplots, violin plots, temporal line charts, scatter plots, heatmaps, and a pair plot.
>
> - **Chart 1 (Target Distribution):** Shows moderate class imbalance: **53.17% Standard**, **29.00% Poor**, and **17.83% Good**. Because `Good` is only ~18%, I chose **Macro-F1** and per-class Recall alongside Accuracy as primary metrics.
> - **Chart 6 (`Credit_Mix` vs `Credit_Score`):** Customers with a **`Bad` Credit Mix** fall into `Poor` **60.1%** of the time and achieve `Good` only **1.5%** of the time, while `Good` Credit Mix achieves **48.9% `Good`** scores.
> - **Chart 7 (`Payment_of_Min_Amount`):** Customers paying only the minimum due drop to just **3.7% `Good`** scores versus **38.3% `Good`** among those who pay more than the minimum.
> - **Charts 8 & 9 (`Outstanding_Debt`, `Interest_Rate`, `Delay_from_due_date`):** All three decrease monotonically as credit score improves. For instance, average delay drops from **29.7 days (`Poor`)** to **19.8 days (`Standard`)** and **11.0 days (`Good`)**.
> - **Chart 14 (Correlation Heatmap):** Confirms strong negative correlations with `Interest_Rate` (-0.48), `Delay_from_due_date` (-0.43), `Num_Credit_Inquiries` (-0.43), and `Outstanding_Debt` (-0.39), and a strong positive correlation with `Credit_History_Age` (+0.39)."

### 3:15 – 4:00 | Statistical Hypothesis Testing *(Show Section 5)*
> "To validate our visual insights statistically at $\\alpha = 0.05$, I conducted three hypothesis tests:
> 1. **One-Way ANOVA & Kruskal-Wallis** on `Outstanding_Debt` across credit tiers gave $F = 9,115.5$ with $p < 0.0001$, confirming significant debt differences.
> 2. **Chi-Square Test of Independence** between `Credit_Mix` and `Credit_Score` gave $\\chi^2 = 40,489.4$ with Cramér's $V = 0.45$ and $p < 0.0001$, proving strong dependency.
> 3. **One-Way ANOVA** on `Delay_from_due_date` gave $F = 11,464.1$ with $p < 0.0001$, proving payment delays strongly separate score tiers."

### 4:00 – 5:45 | Feature Engineering, ML Modeling & Explainability *(Show Sections 6 & 7)*
> "Before modeling, I dropped PII/identifier columns (`ID`, `Customer_ID`, `Name`, `SSN`) and collinear `Annual_Income` ($r = 0.998$ with `Monthly_Inhand_Salary`). I used an **80:20 Stratified Train-Test Split** and wrapped `StandardScaler` and `OneHotEncoder` inside a `ColumnTransformer` within `scikit-learn` Pipelines to eliminate data leakage.
>
> I trained and tuned three distinct classification models using 3-fold `StratifiedKFold` cross-validation optimizing **Macro-F1**:
> - **Logistic Regression** achieved **66.21% Accuracy** and **0.6576 Macro-F1** after tuning `C=0.1` and `class_weight='balanced'`.
> - **HistGradientBoostingClassifier** improved from **79.77%** to **81.94% Accuracy** and **0.8137 Macro-F1** after tuning `max_leaf_nodes=127` and `learning_rate=0.05`.
> - **Random Forest Classifier** was our top performer, reaching **83.86% Accuracy**, **0.8349 Macro-F1**, and **0.9405 ROC-AUC (OvR)**, with **87.9% Recall on `Poor`** and **85.1% Recall on `Good`**.
>
> I also ran a **`StratifiedGroupKFold` audit** grouped by `Customer_ID` to check performance on 100% unseen customers, achieving **69.64% Accuracy**, which highlights how longitudinal customer behavior differs from unseen-customer cold starts.
>
> Finally, Gini Importance and test-set **Permutation Importance** confirmed `Interest_Rate`, `Outstanding_Debt`, `Credit_Mix`, `Delay_from_due_date`, and `Credit_History_Age` as our top predictors."

### 5:45 – 6:30 | Deployment, Business Recommendations & Conclusion *(Show Section 8)*
> "In Section 8, I saved the complete preprocessing and tuned Random Forest pipeline to `credit_score_model.joblib`, reloaded it, and verified predictions on unseen test records.
>
> From a business standpoint, Paisabazaar can use this model to:
> 1. Flag high-risk `Poor` applicants early to reduce partner default exposure.
> 2. Send proactive nudges to minimum-only payers and users with frequent hard credit inquiries.
> 3. Recommend personalized, risk-priced loan and credit-builder products using predicted tier probabilities.
>
> Thank you for watching!"
