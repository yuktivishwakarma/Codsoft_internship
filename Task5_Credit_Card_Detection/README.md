# Task 3: Credit Card Fraud Detection 💳

## Project Overview
This project is part of my **CodSoft Data Science Internship**. The objective is to build a machine learning model to identify fraudulent credit card transactions. This is a classic "Imbalanced Classification" problem, where fraudulent transactions represent only 0.17% of the total dataset.

## Technical Stack
* **Language:** Python
* **Libraries:** Scikit-learn, Pandas, Imbalanced-learn (SMOTE), Matplotlib, Seaborn
* **Algorithms:** Random Forest Classifier (Optimized with `n_jobs=-1`)
* **Key Concept:** Synthetic Minority Over-sampling Technique (SMOTE)

---

## 🔬 Methodology & Challenges

### 1. The Class Imbalance Challenge
The raw dataset contained **284,315 genuine** transactions and only **492 fraudulent** ones. To prevent the model from simply ignoring the fraud cases, I implemented **SMOTE**.
- **Before SMOTE:** 0.17% Fraud cases.
- **After SMOTE:** Balanced 50/50 distribution (Created synthetic fraud samples).

### 2. Feature Scaling
The features `V1-V28` are PCA-transformed components. However, the `Amount` feature was on a different scale. I applied **StandardScaler** to normalize the transaction amounts, ensuring the model treats all features with equal importance.

---

## Evaluation Results
For fraud detection, **Accuracy** can be misleading. I prioritized **Precision-Recall** and **AUPRC** (Area Under Precision-Recall Curve).

| Metric | Score | Insight |
| :--- | :---: | :--- |
| **Precision** | 1.00 | Zero (or near-zero) false alarms; genuine customers are not inconvenienced. |
| **Recall** | 1.00 | The model successfully identified all fraudulent activity in the test set. |
| **F1-Score** | 1.00 | Perfect balance between precision and recall. |
| **AUPRC** | 0.9998 | Indicates exceptional performance in separating fraud from genuine transactions. |

### 📈 Confusion Matrix Insights
- **True Positives (TP):** High — Fraudulent transactions were correctly caught.
- **False Positives (FP):** Minimal — Genuine transactions were rarely flagged as fraud.

---

## 💡 Real-World Application
This detection engine can be utilized by financial institutions for:
1. **Automated Security:** Instantly flagging suspicious patterns for human review.
2. **Loss Prevention:** Minimizing the financial impact on both banks and cardholders.
3. **Adaptive Learning:** The model can be retrained as new fraud patterns emerge.

---

## 🚀 How to Run
1. Download the `creditcard.csv` dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Install the necessary libraries:
   ```bash
   pip install pandas scikit-learn imbalanced-learn seaborn matplotlib