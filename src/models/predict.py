"""
src/models/predict.py
======================
Inference functions — used by the Streamlit app.
"""

import pickle
import numpy as np
import pandas as pd


def load_model(path: str = "models/lgbm_credit_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict_single(model, feature_dict: dict) -> dict:
    """
    Given a dict of feature values, return prediction results.
    Used by the Streamlit app.

    Returns:
        {
            'probability': float,    # probability of default (0-1)
            'credit_score': int,     # 0-100 (higher = safer)
            'risk_label': str,       # 'Low' / 'Medium' / 'High'
            'recommendation': str,   # 'Approve' / 'Decline'
        }
    """
    X = pd.DataFrame([feature_dict])
    prob_default = float(model.predict_proba(X)[0][1])
    credit_score = int((1 - prob_default) * 100)

    if prob_default < 0.3:
        risk_label = "Low"
        recommendation = "Approve"
    elif prob_default < 0.6:
        risk_label = "Medium"
        recommendation = "Review manually"
    else:
        risk_label = "High"
        recommendation = "Decline"

    return {
        "probability": round(prob_default, 4),
        "credit_score": credit_score,
        "risk_label": risk_label,
        "recommendation": recommendation,
    }
