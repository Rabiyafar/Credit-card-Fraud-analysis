#  Credit Card Fraud Detection using Machine Learning

##  Project Overview

This project focuses on detecting fraudulent credit card transactions using machine learning techniques.  
The dataset contains real-world anonymized transactions and is highly imbalanced, making fraud detection a challenging classification problem.

---

##  Dataset Information

- Total Records: **284,807 transactions**
- Features: **31 (including Time, Amount, and PCA-transformed features V1–V28)**
- Target Variable:
  - 0 → Non-Fraud
  - 1 → Fraud

### Key Observation:
- Fraud cases are extremely rare: **~0.17% of total transactions**

---

##  Exploratory Data Analysis (EDA)

### Data Quality
- No missing values in the dataset
- All features are numerical (float64/int64)

### Class Imbalance
- Severe class imbalance detected:
  - Majority: Non-Fraud
  - Minority: Fraud

---

##  Key Statistical Insights

### Kolmogorov-Smirnov Test (Feature Separability)

The Kolmogorov-Smirnov (KS) test is used to measure whether two distributions are significantly different.

In this project, it compares:
- Distribution of each feature for Fraud vs Non-Fraud transactions

### Why it is important here:
- Fraud detection is a highly imbalanced classification problem
- Standard metrics alone do not show feature separability
- KS test helps identify which features naturally separate the classes


| Feature | KS Statistic | Interpretation |
|--------|--------------|---------------|
| V1 | 0.475 | Moderate separation |
| V2 | 0.633 | Strong separation |
| V3 | 0.704 | Very strong separation |
| V4 | 0.766 | Highly significant separation |
| V5 | 0.436 | Moderate separation |

 All p-values are extremely small (< 1e-80), indicating strong statistical difference between fraud and non-fraud distributions.
 Features like V3 and V4 show strong statistical difference between fraud and non-fraud
 This suggests they are highly useful for predictive modeling
---

##  Feature Distribution Overlap

To further understand separability, a Gaussian KDE-based overlap score was computed.

- Feature V4 Overlap Score: **0.2519**

### What this means:
- The overlap score measures how much the fraud and non-fraud distributions intersect
- Lower overlap → better separability → easier classification

### Insight:
- V4 shows relatively low overlap, confirming strong predictive power

This confirms that some PCA-transformed features already carry strong predictive signal.

---

##  Machine Learning Models

##  Why These Models Were Chosen?

### 1. Logistic Regression
- Baseline linear model
- Works well for linearly separable data
- Highly interpretable

### 2. Random Forest (Preferred Model)

Random Forest is an ensemble learning method that builds multiple decision trees and combines their outputs.

### Why it works better here:
- Captures non-linear patterns in transaction data
- Robust to outliers
- Handles feature interactions automatically
- Works well with imbalanced data (especially after SMOTE)


Two models were trained:

### 1. Logistic Regression
- ROC AUC: **0.9698**
- High recall for fraud detection (**0.92**)
- Very low precision (**0.06**) → many false positives

### Why it struggled:
- Fraud data is non-linear
- Severe class imbalance reduces precision
- Result: High recall but many false positives


### 2. Random Forest
- ROC AUC: **0.9731**
- Balanced performance:
  - Precision: **0.85**
  - Recall: **0.84**
 
### Result:
- Better balance between precision and recall
- Higher ROC-AUC score (0.973)
- More practical for real-world deployment

---

##  Model Comparison

| Model | ROC AUC | Fraud Recall | Precision |
|------|--------|-------------|-----------|
| Logistic Regression | 0.9698 | 0.92 | 0.06 |
| Random Forest | **0.9731** | 0.84 | **0.85** |

---

##  Key Insights

- Dataset is highly imbalanced → accuracy is misleading
- ROC-AUC is a better evaluation metric
- Logistic Regression favors fraud detection (high recall)
- Random Forest provides better balance between precision and recall

---

##  Business Interpretation

In real-world financial systems:
- Missing fraud (false negatives) is costly
- However, too many false alarms disrupt customer experience

 Therefore:
- Logistic Regression → better for maximum fraud detection
- Random Forest → better for production deployment

---

##  Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Seaborn, Matplotlib
- SciPy
- SMOTE (Imbalanced learning)

---

##  Conclusion

This project demonstrates a complete machine learning pipeline:
- Exploratory Data Analysis
- Statistical testing (KS Test)
- Handling imbalanced data (SMOTE)
- Model training & evaluation
- Business-level interpretation

---

##  Author

Rabiya Farheen  
Master’s in Data Science (Germany)  
