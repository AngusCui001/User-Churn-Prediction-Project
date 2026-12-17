# Customer Churn Prediction and Tiered Retention Strategy

An end-to-end customer churn prediction project built with Python, Pandas, scikit-learn and XGBoost: data cleaning, exploratory analysis, modelling and evaluation, and a retention strategy tiered by risk.

## 📌 Project Overview

Using a public dataset of 7,043 subscription customers, this project predicts which customers will churn and turns the predictions into a retention plan that can be acted on.

On a test set (1,409 customers) that took no part in training or tuning:

| Metric | Result |
|---|---|
| ROC-AUC | 0.850 |
| PR-AUC | 0.665 |
| Recall / Precision / F1 (threshold 0.35) | 73% / 58% / 0.64 |
| Contacting the riskiest 20% of customers | Reaches 52% of actual churners |

The full analysis is in [`notebooks/churn_analysis.ipynb`](notebooks/churn_analysis.ipynb).

![Cumulative gains curve](figures/cumulative_gains.png)

## 🎯 Business Questions

- Which customers are most likely to churn?
- Which factors are most strongly linked to churn?
- With a limited retention budget, who should be contacted first?
- Which retention approach suits each type of high-risk customer?

## 🛠️ Tools & Technologies

- **Data processing**: Python, Pandas, NumPy
- **Modelling**: scikit-learn (logistic regression, random forest, Pipeline, cross-validation, randomised search), XGBoost
- **Class imbalance**: imbalanced-learn (SMOTE), class weights, threshold selection
- **Model interpretation**: permutation importance, partial dependence plots
- **Visualisation**: Matplotlib
- **Environment**: Jupyter Notebook

## 🔄 Project Workflow

```
Raw data (7,052 rows)
   ↓  de-duplication, type fixes, missing values
Clean data (7,043 customers)
   ↓  exploratory analysis: churn rate by segment
Stratified split: 80% train / 20% test
   ↓  5-fold cross-validation on the training set
Model comparison (3 models × 3 imbalance strategies)
   ↓  randomised search, model chosen on cross-validation score
Test-set evaluation (used once)
   ↓  permutation importance, partial dependence
Customer segments (risk × value) → retention strategy
```

## 🧹 Data Cleaning

- Dropped 9 fully duplicated rows.
- `total_consumption` was read as text, with 11 values that were a single space. All 11 customers have a tenure of 0, meaning new customers with no spend yet, so they are filled with 0, not the mean.
- `pay_method` has 12 missing values, filled with the mode. Imputation happens inside the modelling pipeline and uses the training-set mode only.
- Continuous features keep their raw values and are not binned.

## 🤖 Modelling & Evaluation

**Guiding rule**: the test set takes no part in any fitting until the final evaluation. Imputation, scaling, one-hot encoding and oversampling all sit inside a `Pipeline` and run on training folds only.

**What the model comparison showed**

- Logistic regression, random forest and XGBoost all reach a cross-validated ROC-AUC of 0.84–0.85. A simple model is enough.
- Class weights and SMOTE do not improve ranking; they only move the decision threshold. The final approach therefore does no resampling and chooses the threshold directly on out-of-fold predictions from the training set.
- The final model is a tuned XGBoost (100 trees, depth 3).

**A mistake worth noting: SMOTE before the split**

Many churn tutorials apply SMOTE to the full dataset and only then split into training and test sets. An earlier version of this project did the same and reported an F1 of 0.84. Section 5 of the notebook puts the two workflows side by side:

| Workflow | F1 |
|---|---|
| SMOTE before the split (synthetic samples leak into the test set) | 0.85 |
| SMOTE inside the cross-validation pipeline | 0.57 |

The extra 0.3 or so comes entirely from data leakage.

![ROC and PR curves](figures/roc_pr_curves.png)

## 🔎 Key Insights

- **Contract type is the strongest factor**: month-to-month customers churn at 43%, one-year at 11% and two-year at 3%.
- **Churn is concentrated early**: customers in their first 6 months churn at 53%; those past 4 years churn at 9.5%.
- **High spenders carry more risk**: predicted churn probability rises clearly once average monthly spend passes 70.
- **The ranking works**: the riskiest 10% of customers churn at 77%, 2.9 times the overall rate.

![Churn rate by tenure](figures/churn_by_tenure.png)

![Churn rate by segment](figures/churn_by_segment.png)

![Feature importance](figures/feature_importance.png)

## 💡 Tiered Retention Strategy

| Segment | Share | Actual churn rate | Suggested action |
|---|---|---|---|
| High risk · high value | 15% | 68% | Invest here first; steer towards a longer contract; personal follow-up |
| High risk · low value | 5% | 69% | Mostly new customers about 2 months in; fix onboarding and keep costs low |
| Medium risk | 30% | about 31% | Low-cost automated contact |
| Low risk | 50% | about 7% | No extra intervention |

These actions are hypotheses derived from the model and have not been validated in practice. The model shows who is more likely to churn, not which intervention works, so they need an A/B test before rollout.

## 📂 Data

The data is a column-renamed version of the public [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dataset, originally about subscriber churn at a telecom operator. This project keeps the column names from the data file and treats it as a churn problem in a subscription or membership business. It is practice data and does not describe any real company.

## 📁 Project Structure

```
churn-prediction/
├── data/
│   └── data.csv                     # dataset
├── notebooks/
│   └── churn_analysis.ipynb         # full analysis
├── figures/                         # charts exported by the notebook
├── requirements.txt
└── README.md
```

## ▶️ How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/churn_analysis.ipynb
```

The notebook takes about 1 minute to run from top to bottom. Verified with Python 3.13, pandas 3.0, scikit-learn 1.9, xgboost 3.4 and imbalanced-learn 0.14; numbers may differ slightly under other versions.

## 🚀 Skills Demonstrated

- **Data cleaning**: finding hidden missing values and choosing how to fill them from what they mean in the business
- **Experiment design**: a leak-free modelling workflow, stratified cross-validation, an isolated test set
- **Model evaluation**: separating ranking metrics from threshold metrics, and choosing a threshold to fit the business goal
- **Model interpretation**: turning model output into conclusions the business can use
- **Business translation**: customer segmentation, cumulative gains analysis, retention strategy design

## 📝 What I Learned

- A high metric does not mean a good model. Fixing the data leak brought F1 down from 0.84 to 0.64, and the lower figure is the one that would hold up in production.
- Class imbalance does not always call for resampling. On this data SMOTE and class weights only moved the threshold; choosing the threshold directly is simpler and works as well.
- A more complex model is not always better. Logistic regression and the tuned XGBoost differ by less than 0.01 in ROC-AUC.
- Prediction is only the first step. A model can say who will churn but not how to keep them; that takes an experiment.

## ⚠️ Limitations

- The data has no timestamps, so the training and test sets cannot be split by time.
- It contains static attributes only, with no behavioural history such as recent changes in activity.
- The findings are associations, not causes.
- Predicting who will churn is not the same as predicting who can be retained; the latter needs uplift modelling and experimental data.

## 👤 Author

**Your Name**

- GitHub: add your GitHub profile link
- Email / LinkedIn: add your contact details
