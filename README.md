# Student Score Prediction

## Overview

This project predicts student exam scores using machine learning techniques. The objective is to understand how different academic and lifestyle factors influence a student's final exam performance.

The project demonstrates a complete regression workflow including data preprocessing, feature scaling, model training, evaluation, and model persistence.

---

## Dataset

Dataset contains 10,000 student records with the following features:

### Features

* study_hours
* attendance
* sleep_hours
* internet_usage
* assignments_completed
* previous_score

### Target

* exam_score

---

## Machine Learning Workflow

### Data Preprocessing

* Train-Test Split
* Feature Scaling using StandardScaler
* Pipeline Implementation

### Model

* Linear Regression

### Evaluation Metrics

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score

---

## Results

| Metric   | Value |
| -------- | ----- |
| MAE      | 6.92  |
| RMSE     | 8.79  |
| R² Score | 0.66  |

---

## Feature Importance Analysis

After standardization, the most influential features were:

1. Study Hours
2. Assignments Completed
3. Previous Score

Internet Usage showed a negative relationship with exam performance.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* Seaborn

---

## Project Structure

student-score-prediction/

├── data/

├── notebooks/

├── src/

├── models/

├── images/

├── README.md

├── requirements.txt

└── .gitignore

---

## Key Concepts Demonstrated

* Supervised Learning
* Regression
* Feature Scaling
* Pipelines
* Model Evaluation
* Model Interpretation
* Model Persistence

---

## Future Improvements

* Try Random Forest Regressor
* Hyperparameter Tuning
* Feature Engineering
* Cross Validation

## Results

Mean Absolute Error: 6.917285717910664
Root Mean Squared Error: 8.793159369855417
R-squared: 0.6634458623051924

## Learned Concepts

- Train Test Split
- StandardScaler
- Pipeline
- Linear Regression
- Model Evaluation