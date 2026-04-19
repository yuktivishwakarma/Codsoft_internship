# Task 2: Movie Rating Prediction with Python 🎬

## Project Overview
This project is part of my **CodSoft Data Science Internship**. The objective is to analyze a historical dataset of Indian movies and build a regression model to estimate the rating given to a movie based on features like genre, director, and actors. This project explores the transition from raw, "messy" data to actionable insights in the Indian film industry.

## Technical Stack
* **Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
* **Concepts:** Regression Analysis, Target Encoding, Data Cleaning, Regular Expressions (Regex)

---

## Data Preprocessing & Cleaning
The **IMDb India Movies** dataset required extensive cleaning to make it machine-learning ready:
* **Regex Extraction:** Extracted numeric years from strings like `(2022)` and movie durations from strings like `120 min`.
* **Type Casting:** Converted object-type columns to floats to allow mathematical operations.
* **Missing Value Imputation:** Handled missing values in `Votes`, `Year`, and `Duration` using median values to preserve data integrity.
* **Target Encoding:** Used a "Mean Encoding" strategy for `Director` and `Actor` columns, replacing names with their historical average rating. This prevents the "curse of dimensionality" while retaining the predictive power of famous personalities.

---

## Model Performance Results
I evaluated the data using two different regression techniques. The **Random Forest Regressor** significantly outperformed the baseline Linear Regression model.

Model                     MAE     RMSE R2 Score
--------------------------------------------------
Linear Regression       0.491    0.669    0.760
Random Forest           0.415    0.616    0.796

---

## Feature Importance (What Drives Ratings?)
The model reveals which factors are the biggest predictors of a movie's rating:

 Feature  Importance
Director    0.676566
 Actor 3    0.099663
 Actor 2    0.089831
 Actor 1    0.070782
   Votes    0.034796
    Year    0.011163
   Genre    0.009992
Duration    0.007207

---

## Key Business Insights
This model is not just a technical exercise; it has real-world applications:
1. **Risk Mitigation:** Helps production houses evaluate the potential success of a script-director-actor combination before investing.
2. **Content Selection:** Assists OTT platforms (like Netflix/Prime) in making data-driven decisions for acquiring regional or independent films.
3. **Marketing Strategy:** Identifies how much audience engagement (`Votes`) is required to sustain high ratings.

---

## How to Run
1. Clone the repository and navigate to the `Task2_Movie_Rating_Prediction` folder.
2. Ensure you have the `IMDb Movies India.csv` file in the directory.
3. Install dependencies: `pip install pandas scikit-learn seaborn matplotlib`.
4. Open and run the `movie_rating_analysis.ipynb` notebook.