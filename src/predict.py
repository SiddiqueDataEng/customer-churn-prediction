"""
Churn Prediction Inference Script
"""

import pandas as pd
import joblib
import sys
from train_model import ChurnPredictor


def predict_churn(input_file, output_file, model_file='models/churn_model.pkl'):
    """Run predictions on new data"""
    
    # Load model
    predictor = ChurnPredictor()
    predictor.load_model(model_file)
    
    # Load new data
    df = pd.read_csv(input_file)
    print(f"Loaded {len(df)} records for prediction")
    
    # Preprocess
    df_processed = predictor.preprocess_data(df)
    X = df_processed[predictor.feature_names]
    
    # Predict
    predictions, probabilities = predictor.predict(X)
    
    # Add results to dataframe
    df['churn_prediction'] = predictions
    df['churn_probability'] = probabilities
    df['risk_level'] = pd.cut(probabilities, 
                               bins=[0, 0.3, 0.7, 1.0],
                               labels=['Low', 'Medium', 'High'])
    
    # Save results
    df.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")
    
    # Summary
    print(f"\nPrediction Summary:")
    print(f"Total customers: {len(df)}")
    print(f"Predicted churners: {predictions.sum()}")
    print(f"Churn rate: {predictions.mean():.2%}")
    print(f"\nRisk Distribution:")
    print(df['risk_level'].value_counts())


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python predict.py <input_file> <output_file>")
        sys.exit(1)
    
    predict_churn(sys.argv[1], sys.argv[2])
