"""
src/explainability/shap_utils.py
==================================
SHAP-based explanation utilities.
Used both in notebooks and in the Streamlit app.
"""

import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_explainer(model, X_background: pd.DataFrame):
    """
    Create a SHAP TreeExplainer.
    X_background: a sample of training data (100-500 rows is enough)
    """
    explainer = shap.TreeExplainer(model)
    return explainer


def explain_single(explainer, X_instance: pd.DataFrame, plot: bool = True):
    """
    Explain a single prediction with a waterfall plot.
    X_instance: single-row DataFrame
    Returns shap_values array for that instance.
    """
    shap_values = explainer.shap_values(X_instance)

    # For binary classification, shap_values is a list [class0, class1]
    # We want class 1 (default = risky)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
        base = explainer.expected_value[1]
    else:
        sv = shap_values[0]
        base = explainer.expected_value

    if plot:
        shap.waterfall_plot(
            shap.Explanation(
                values=sv,
                base_values=base,
                data=X_instance.iloc[0].values,
                feature_names=list(X_instance.columns),
            ),
            max_display=12,
        )

    return sv, base


def plain_language_reasons(shap_values, feature_names, top_n: int = 3):
    """
    Convert SHAP values into human-readable approve/decline reasons.
    Used in the Streamlit app to display explanations to loan officers.

    Returns:
        risk_factors   (list of str) — features that increased default risk
        protect_factors (list of str) — features that decreased risk
    """
    pairs = sorted(
        zip(shap_values, feature_names),
        key=lambda x: abs(x[0]),
        reverse=True
    )

    risk_factors = []
    protect_factors = []

    for val, feat in pairs[:top_n * 2]:
        label = feat.replace('_', ' ').title()
        if val > 0:
            risk_factors.append(f"⚠️  {label} increased default risk  ({val:+.3f})")
        else:
            protect_factors.append(f"✅  {label} reduced default risk  ({val:+.3f})")

        if len(risk_factors) >= top_n and len(protect_factors) >= top_n:
            break

    return risk_factors[:top_n], protect_factors[:top_n]


def summary_plot(explainer, X_sample: pd.DataFrame, max_display: int = 20):
    """
    Global feature importance — shows which features matter most overall.
    Use in notebook 04 to decide your SELECTED_FEATURES list.
    """
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap.summary_plot(shap_values[1], X_sample, max_display=max_display)
    else:
        shap.summary_plot(shap_values, X_sample, max_display=max_display)
