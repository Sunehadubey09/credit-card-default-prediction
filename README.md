# Credit Card Default Prediction: Good vs Bad Customers for Granting Credit

Predicting which credit card customers will default next month, comparing 7 classification algorithms, and choosing a **decision threshold that minimises the bank's expected loss** instead of maximising accuracy.

![Default rate by repayment status](default_by_repayment_status.png)

## Problem
Banks grew their card customer base quickly, but many customers could not repay on time. The goal is to judge each customer's credibility from their credit history, to **minimise risk and maximise profit**.

## Data
30,000 credit card clients in Taiwan (April–September 2005): credit limit, demographics, 6 months of repayment status, bill amounts and payments. [Source: UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). Save it as `Credit_Card_Default.csv` in this folder to re-run the notebook.

## Approach
1. **Data cleaning:** merged undocumented EDUCATION (0, 5, 6) and MARRIAGE (0) codes, removed 35 duplicate customers, and renamed `PAY_0` to `PAY_1`
2. **EDA:** default rates by repayment status, credit limit, age and demographics
3. **Feature engineering:** utilisation, payment ratio, months late and maximum delay
4. **Models:** Logistic Regression, Naive Bayes, KNN, Decision Tree, Random Forest, Gradient Boosting and a Neural Network (MLP), with class weighting for the 22% minority class
5. **Evaluation:** ROC-AUC, precision, recall and F1, since accuracy is misleading on imbalanced data
6. **Tuning:** GridSearchCV on Gradient Boosting
7. **Cost-based threshold:** chose the cut-off that minimises expected loss, assuming a missed defaulter costs 5× a wrongly refused customer

## Key results
- **Best model:** tuned Gradient Boosting, test **ROC-AUC 0.78**, in line with published results on this dataset
- **Threshold matters as much as the algorithm.** Moving from 0.5 to the cost-optimal **0.16** catches **75% of defaulters instead of 35%** and **cuts expected loss by about 26%**.
- **The riskiest 20% of customers contains about half of all defaulters**, a ranking a bank can use to review, re-price or approve quickly.
- **Strongest drivers:** the latest repayment status, number of late months, worst delay and credit utilisation. Demographics add little.

![Expected cost vs threshold](cost_vs_threshold.png)

## Files
| File | Contents |
|---|---|
| `Capstone1_Credit_Card_Default.ipynb` | Full analysis, with outputs |
| `requirements.txt` | Python dependencies |

**Tools:** Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
