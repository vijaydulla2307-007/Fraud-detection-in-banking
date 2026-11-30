# Banking Fraud Detection Using Machine Learning

## Internship Details

* **Internship Provider:** CODTECH
* **Intern ID:** CITS9000
* **Project:** Fraud Detection in Banking
* **Domain:** Data Science and Machine Learning

## Project Overview
## Live Demo

**Live Web Application:** https://codtech-fraud-detection-bcmqfndfpsetunhftd3xbr.streamlit.app/

**GitHub Repository:** https://github.com/Akshay080107/CODTECH-Fraud-Detection


This project uses machine learning to identify potentially fraudulent banking transactions. A Random Forest Classifier is trained using a real-world public credit card transaction dataset.

The model learns patterns from historical transactions and predicts whether a transaction is genuine or potentially fraudulent.

## Objectives

* Analyze transaction data.
* Identify fraudulent and genuine transactions.
* Prepare data for machine learning.
* Train a Random Forest classification model.
* Evaluate the model using appropriate performance metrics.
* Visualize results and feature importance.

## Dataset

The project uses the Credit Card Fraud Detection dataset provided by the Machine Learning Group at Université Libre de Bruxelles.

**Dataset source:** https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The dataset contains 284,807 transactions and 31 columns, including the target column `Class`.

* `Class = 0`: Genuine transaction
* `Class = 1`: Fraudulent transaction

The dataset contains historical transactions from European cardholders in September 2013. Most features are anonymized numerical components obtained using Principal Component Analysis (PCA).

## Technologies Used

* Python
* Google Colab
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Joblib

## Machine Learning Algorithm

**Random Forest Classifier**

The model uses 100 decision trees and class weighting to help address the imbalance between genuine and fraudulent transactions.

## Project Workflow

1. Load the dataset.
2. Explore the data and check for missing values.
3. Visualize genuine and fraudulent transactions.
4. Split the data into training and testing sets.
5. Scale the `Time` and `Amount` features.
6. Train the Random Forest model.
7. Predict transaction classes.
8. Evaluate accuracy, precision, recall, and F1-score.
9. Visualize the confusion matrix.
10. Generate a classification report.
11. Examine feature importance.
12. Save the trained model and scaler.

## Evaluation Metrics

The model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix
* Classification Report

Because fraudulent transactions are rare, accuracy alone is not sufficient to evaluate the model.

## Project Files

* `CODTECH_Fraud_Detection.ipynb` — Notebook containing the project code, analysis, visualizations, training, and evaluation.

The dataset is not included in this repository. Download it from the source above and load it into Google Colab to run the notebook.

## Limitations

This project is an educational machine learning demonstration based on historical data. Its predictions are not guaranteed to be correct and should not be used alone to make real banking decisions. The dataset does not represent current Indian banking transactions.

## Author

CODTECH Data Science Intern

**Intern ID:** CITS9000
