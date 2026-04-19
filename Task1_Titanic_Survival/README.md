# Task 1: Titanic Survival Prediction 🚢

## Project Overview
This project is part of my **CodSoft Data Science Internship**. The goal is to build a machine learning model that predicts whether a passenger survived the Titanic shipwreck based on features like age, gender, ticket class, and titles.

## Technical Stack
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-learn
- **Visualization:** Matplotlib, Seaborn (used for EDA)
- **Environment:** VS Code / Jupyter Notebook

---

## Machine Learning Pipeline

### 1. Feature Engineering 
To improve model accuracy, I implemented a robust preprocessing pipeline:
* **Title Extraction:** Extracted titles (Mr, Miss, Mrs, Master) from names to capture social status.
* **Missing Value Imputation:** Filled missing ages using the median age of specific groups (Class + Sex).
* **Family Dynamics:** Created `FamilySize` and `IsAlone` features to see if traveling with family affected survival chances.
* **Log Transformation:** Applied to `Fare` to handle skewed data distribution.

### 2. Model Selection & Comparison
I compared four different algorithms using **5-Fold Stratified Cross-Validation** to ensure the results were stable and not due to luck:
* Logistic Regression
* **Random Forest (Best Performer)**
* Gradient Boosting
* Support Vector Machine (SVM)

---

## Model Performance Results

| Model | CV Acc | ± | Test Acc | AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.817 | 0.018 | 0.804 | 0.850 |
| **Random Forest** | 0.817 | 0.023 | **0.821** | 0.847 |
| **Gradient Boosting** | 0.822 | 0.024 | 0.793 | 0.827 |
| **SVM** | 0.820 | 0.021 | 0.816 | **0.862** |

> The **Random Forest** model emerged as the top performer for generalization.

### Final Model Evaluation (Random Forest)
The classification report shows how well the model predicted each category:

| Category | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Died** (0) | 0.84 | 0.88 | 0.86 | 110 |
| **Survived** (1) | 0.79 | 0.72 | 0.76 | 69 |
| **Accuracy** | | | **0.82** | **179** |

---

##  Key Insights
The model identified these features as the most important in determining survival:

| Feature | Importance |
| :--- | :--- |
| **Title** | 0.2328 |
| **Sex** | 0.2230 |
| **Fare** | 0.1179 |
| **Age** | 0.0839 |
| **Pclass** | 0.0764 |
| **HasCabin** | 0.0683 |
| **FamilySize** | 0.0550 |
| **FareBin** | 0.0394 |

* **Gender & Title:** Being female or having the title "Master" (young boys) were the strongest predictors of survival.
* **Social Class:** Passengers in 1st Class had a significantly higher survival rate than those in 3rd Class.
* **Cabin:** Passengers with a recorded Cabin number had a higher survival rate, likely indicating their proximity to the lifeboats.

---

## 🚀 How to Run
1.  Clone this repository.
2.  Ensure you have the `Titanic-Dataset.csv` in the same folder.
3.  Install dependencies: 
    ```bash
    pip install pandas scikit-learn numpy matplotlib seaborn
    ```
4.  Open the Jupyter Notebook `titanic_analysis.ipynb` and run all cells.
