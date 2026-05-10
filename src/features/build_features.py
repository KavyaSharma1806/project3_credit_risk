"""
src/features/build_features.py
================================
All feature engineering functions for the credit risk model.
Each function takes a DataFrame and returns a DataFrame with new columns added.
Call them in sequence from the notebook or training pipeline.
"""

import pandas as pd
import numpy as np


# ------------------------------------------------------------------
# 1. Income & employment features
# ------------------------------------------------------------------

def income_regularity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Proxy for financial regularity using Home Credit columns.
    In a real AA-framework deployment these would come from
    UPI transaction history and bank statement parsing.
    """
    df = df.copy()
    df['income_per_day_employed'] = (
        df['AMT_INCOME_TOTAL'] / (df['DAYS_EMPLOYED'].abs() + 1)
    )
    df['age_years'] = df['DAYS_BIRTH'].abs() / 365
    df['employment_ratio'] = (
        df['DAYS_EMPLOYED'].abs() / (df['DAYS_BIRTH'].abs() + 1)
    )
    # Negative DAYS_EMPLOYED means currently employed — flag it
    df['is_currently_employed'] = (df['DAYS_EMPLOYED'] < 0).astype(int)
    return df


def loan_burden_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Debt-to-income style ratios — key signals for default risk.
    """
    df = df.copy()
    df['loan_to_income'] = df['AMT_CREDIT'] / (df['AMT_INCOME_TOTAL'] + 1)
    df['annuity_to_income'] = df['AMT_ANNUITY'] / (df['AMT_INCOME_TOTAL'] + 1)
    df['credit_to_goods'] = df['AMT_CREDIT'] / (df['AMT_GOODS_PRICE'] + 1)
    return df


# ------------------------------------------------------------------
# 2. Thin-file identification
# ------------------------------------------------------------------

def thin_file_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag applicants with no external credit bureau scores.
    EXT_SOURCE_1/2/3 = external credit scores from bureaus.
    NaN on all three = truly thin-file (no bureau history).
    This is your key segmentation variable.
    """
    df = df.copy()
    ext_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    df['is_thin_file'] = df[ext_cols].isna().all(axis=1).astype(int)
    df['n_bureau_scores'] = df[ext_cols].notna().sum(axis=1)
    # Mean external score (only for non-thin-file — fill 0 for thin-file)
    df['ext_source_mean'] = df[ext_cols].mean(axis=1).fillna(0)
    return df


# ------------------------------------------------------------------
# 3. Document & social features
# ------------------------------------------------------------------

def document_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Number of documents provided — proxy for applicant diligence.
    Home Credit has FLAG_DOCUMENT_2 through FLAG_DOCUMENT_21.
    """
    df = df.copy()
    doc_cols = [c for c in df.columns if c.startswith('FLAG_DOCUMENT_')]
    if doc_cols:
        df['total_documents_provided'] = df[doc_cols].sum(axis=1)
    return df


# ------------------------------------------------------------------
# 4. Handle categoricals
# ------------------------------------------------------------------

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label-encode low-cardinality categoricals.
    LightGBM handles these natively but encoding keeps the
    pipeline explicit and reproducible.
    """
    df = df.copy()
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col] = df[col].astype('category').cat.codes
    return df


# ------------------------------------------------------------------
# 5. Master pipeline — call this from notebooks
# ------------------------------------------------------------------

def build_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all feature engineering steps in order.
    Usage:
        df_features = build_all_features(df_raw)
    """
    df = income_regularity_features(df)
    df = loan_burden_features(df)
    df = thin_file_flag(df)
    df = document_features(df)
    df = encode_categoricals(df)
    return df


# ------------------------------------------------------------------
# 6. Feature selection list (update after SHAP analysis)
# ------------------------------------------------------------------

# TODO: after running SHAP in notebook 04, update this list
# with top 20-30 features by mean |SHAP value|
SELECTED_FEATURES = [
    'AMT_INCOME_TOTAL',
    'AMT_CREDIT',
    'AMT_ANNUITY',
    'AMT_GOODS_PRICE',
    'DAYS_BIRTH',
    'DAYS_EMPLOYED',
    'is_currently_employed',
    'income_per_day_employed',
    'age_years',
    'employment_ratio',
    'loan_to_income',
    'annuity_to_income',
    'credit_to_goods',
    'is_thin_file',
    'n_bureau_scores',
    'ext_source_mean',
    'total_documents_provided',
    'NAME_CONTRACT_TYPE',
    'CODE_GENDER',
    'NAME_INCOME_TYPE',
    'NAME_EDUCATION_TYPE',
    'NAME_FAMILY_STATUS',
    'REGION_RATING_CLIENT',
    'REG_CITY_NOT_WORK_CITY',
    'FLAG_OWN_CAR',
    'FLAG_OWN_REALTY',
]
