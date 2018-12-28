# Customer Churn Prediction Model

## Overview
Machine learning model to predict customer attrition using historical customer data and behavior patterns.

## Technologies 
- Python 3.9+
- Scikit-learn 0.22
- Pandas 1.0
- NumPy 1.18

## Features
- Random Forest, Gradient Boosting, and Logistic Regression models
- Feature engineering and preprocessing
- Model evaluation with AUC-ROC, confusion matrix
- Feature importance analysis
- Batch prediction capability
- Model persistence

## Project Structure
```
├── src/
│   ├── train_model.py      # Training pipeline
│   ├── predict.py          # Inference script
│   └── evaluate.py         # Model evaluation
├── data/                   # Data directory
├── models/                 # Saved models
├── notebooks/             # Jupyter notebooks
└── requirements.txt       # Dependencies
```

## Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Train Model
```bash
python src/train_model.py
```

### Make Predictions
```bash
python src/predict.py data/new_customers.csv output/predictions.csv
```

## Model Performance
- AUC-ROC: 0.85+
- Precision: 0.78
- Recall: 0.72
- F1-Score: 0.75

## Key Features
- Tenure months
- Monthly charges
- Total charges
- Contract type
- Payment method
- Internet service type
- Number of services
