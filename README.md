# Week 3: Linear and Logistic Regression

## Project Title
Wine Quality Prediction Using Machine Learning

## 1. Project Overview
This project implements Linear Regression and Logistic Regression models using the Red Wine Quality dataset from the UCI Machine Learning Repository.

The main objective is to predict wine quality using its physicochemical properties and evaluate the performance of both machine learning models.

## 2. Dataset
- Dataset: Red Wine Quality Dataset
- Source: UCI Machine Learning Repository
- Original records: 1599
- Features: 11
- Target variable: Quality

## 3. Technologies Used
- Python 3.11
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code

## 4. Data Preprocessing
- Loaded the CSV dataset.
- Checked missing values.
- Identified and removed duplicate records.
- Removed missing values.
- Separated input features and target variable.

## 5. Exploratory Data Analysis
Created visualizations:
1. Wine Quality Distribution
2. Alcohol Content vs Wine Quality
3. Correlation Heatmap

## 6. Machine Learning Models

### Linear Regression
- Predicts numerical wine quality scores.
- Uses an 80:20 train-test split.
- Evaluated using MAE, MSE, RMSE and R² Score.

### Logistic Regression
- Classifies wines into two categories:
  - Good Quality: Quality >= 7
  - Not Good Quality: Quality < 7
- Uses feature scaling.
- Uses an 80:20 stratified train-test split.
- Evaluated using Accuracy, Precision, Recall and F1 Score.

## 7. Model Results

### Linear Regression
- MAE: 0.504
- MSE: 0.431
- RMSE: 0.657
- R² Score: 0.392

### Logistic Regression
- Accuracy: 87.5%
- Precision: 60%
- Recall: 24.3%
- F1 Score: 34.6%

## 8. Conclusion
Both Linear Regression and Logistic Regression were implemented and evaluated successfully using a train-test split.

Linear Regression achieved an R² score of 0.392. Logistic Regression achieved 87.5% accuracy. However, its recall for good-quality wines was relatively low, indicating that further improvements are needed to identify more good-quality wines.

## 9. How to Run the Project

1. Install the required libraries:
   `pip install -r requirements.txt`

2. Run the Python file:
   `python main.py`

## 10. Project Structure

```text
Week-3-Regression/
├── data/
│   ├── winequality-red.csv
│   └── winequality_cleaned.csv
├── results/
│   ├── quality_distribution.png
│   ├── alcohol_vs_quality.png
│   ├── correlation_heatmap.png
│   ├── linear_regression.png
│   ├── logistic_regression.png
│   └── model_comparison.csv
├── main.py
├── test_setup.py
├── requirements.txt
└── README.md
```
## Task 2: Decision Tree and Random Forest

### Objective
The objective of this task is to train and compare Decision Tree and Random Forest classification models using the Red Wine Quality dataset.

### Dataset
- Dataset: Red Wine Quality Dataset
- Source: UCI Machine Learning Repository
- Input features: 11 physicochemical properties
- Target: Wine quality
- Classification:
  - 0 – Not Good (quality below 7)
  - 1 – Good (quality 7 or above)

### Implementation
1. Loaded and prepared the Red Wine Quality dataset.
2. Created a binary target column based on wine quality.
3. Split the dataset into 80% training and 20% testing data.
4. Trained a Decision Tree Classifier.
5. Trained a Random Forest Classifier.
6. Evaluated both models using Accuracy, Precision, Recall and F1-score.
7. Generated a comparison chart and saved the evaluation results.

### Model Performance

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Accuracy | 91.9% | 90.3% |
| Precision | 73.0% | 92.9% |
| Recall | 62.8% | 30.2% |
| F1-score | 67.5% | 45.6% |

### Results
- Decision Tree achieved better accuracy, recall and F1-score.
- Random Forest achieved higher precision.
- Decision Tree provided better overall balanced performance on this test dataset.

### Conclusion
Both classification models were successfully trained and evaluated. The Decision Tree performed better overall than Random Forest for this experiment. This task helped demonstrate how tree-based models can be used for classification and how different evaluation metrics help compare machine learning models.

### Files
- `tree_models.py` – Model training and evaluation code.
- `results/tree_model_comparison.csv` – Model comparison metrics.
- `results/tree_model_comparison.png` – Model comparison visualization.