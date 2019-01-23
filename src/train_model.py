"""
Customer Churn Prediction Model
Machine Learning model to predict customer attrition
Technologies: Python 3.7, Scikit-learn 0.22, Pandas 1.0
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import json
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChurnPredictor:
    """Customer Churn Prediction Model"""
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = None
        
    def load_data(self, filepath):
        """Load customer data"""
        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} records")
        return df
    
    def preprocess_data(self, df):
        """Preprocess and engineer features"""
        logger.info("Preprocessing data...")
        
        # Create copy
        data = df.copy()
        
        # Feature engineering
        data['tenure_months'] = data['tenure']
        data['avg_monthly_charges'] = data['total_charges'] / (data['tenure'] + 1)
        data['charge_per_service'] = data['monthly_charges'] / (data['num_services'] + 1)
        
        # Encode categorical variables
        categorical_cols = data.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != 'churn']
        
        for col in categorical_cols:
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col].astype(str))
            self.label_encoders[col] = le
        
        return data
    
    def prepare_features(self, df, target_col='churn'):
        """Prepare features and target"""
        X = df.drop(columns=[target_col])
        y = df[target_col].map({'Yes': 1, 'No': 0})
        
        self.feature_names = X.columns.tolist()
        return X, y
    
    def train(self, X_train, y_train, model_type='random_forest'):
        """Train the model"""
        logger.info(f"Training {model_type} model...")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        if model_type == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=20,
                min_samples_leaf=10,
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'gradient_boosting':
            self.model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
        elif model_type == 'logistic_regression':
            self.model = LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        
        self.model.fit(X_train_scaled, y_train)
        logger.info("Model training completed")
        
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        logger.info("Evaluating model...")
        
        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.model.predict(X_test_scaled)
        y_pred_proba = self.model.predict_proba(X_test_scaled)[:, 1]
        
        # Metrics
        auc_score = roc_auc_score(y_test, y_pred_proba)
        conf_matrix = confusion_matrix(y_test, y_pred)
        class_report = classification_report(y_test, y_pred)
        
        logger.info(f"AUC Score: {auc_score:.4f}")
        logger.info(f"\nConfusion Matrix:\n{conf_matrix}")
        logger.info(f"\nClassification Report:\n{class_report}")
        
        return {
            'auc_score': auc_score,
            'confusion_matrix': conf_matrix.tolist(),
            'classification_report': class_report
        }
    
    def get_feature_importance(self):
        """Get feature importance"""
        if hasattr(self.model, 'feature_importances_'):
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            return importance_df
        return None
    
    def predict(self, X):
        """Make predictions"""
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)[:, 1]
        return predictions, probabilities
    
    def save_model(self, filepath):
        """Save trained model"""
        logger.info(f"Saving model to {filepath}")
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath):
        """Load trained model"""
        logger.info(f"Loading model from {filepath}")
        model_data = joblib.load(filepath)
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']


def main():
    """Main training pipeline"""
    
    # Initialize predictor
    predictor = ChurnPredictor()
    
    # Load data
    df = predictor.load_data('data/customer_data.csv')
    
    # Preprocess
    df_processed = predictor.preprocess_data(df)
    
    # Prepare features
    X, y = predictor.prepare_features(df_processed)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logger.info(f"Training set: {len(X_train)} samples")
    logger.info(f"Test set: {len(X_test)} samples")
    
    # Train model
    predictor.train(X_train, y_train, model_type='random_forest')
    
    # Evaluate
    metrics = predictor.evaluate(X_test, y_test)
    
    # Feature importance
    importance = predictor.get_feature_importance()
    if importance is not None:
        logger.info(f"\nTop 10 Important Features:\n{importance.head(10)}")
    
    # Save model
    predictor.save_model('models/churn_model.pkl')
    
    # Save metrics
    with open('models/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    logger.info("Training pipeline completed successfully")


if __name__ == "__main__":
    main()
