"""
tests/test_features.py
========================
Run with: pytest tests/
"""

import sys
import pandas as pd
import numpy as np
import pytest

sys.path.append('..')
from src.features.build_features import (
    income_regularity_features,
    loan_burden_features,
    thin_file_flag,
    build_all_features,
)


@pytest.fixture
def sample_df():
    """Minimal dataframe mimicking Home Credit columns."""
    return pd.DataFrame({
        'SK_ID_CURR':     [1, 2, 3],
        'TARGET':         [0, 1, 0],
        'AMT_INCOME_TOTAL': [300000, 150000, 500000],
        'AMT_CREDIT':     [600000, 400000, 800000],
        'AMT_ANNUITY':    [25000, 20000, 30000],
        'AMT_GOODS_PRICE': [550000, 380000, 750000],
        'DAYS_BIRTH':     [-13000, -10000, -16000],
        'DAYS_EMPLOYED':  [-2000, -500, -4000],
        'EXT_SOURCE_1':   [0.5, np.nan, 0.7],
        'EXT_SOURCE_2':   [0.6, np.nan, np.nan],
        'EXT_SOURCE_3':   [np.nan, np.nan, 0.8],
        'NAME_CONTRACT_TYPE': ['Cash loans', 'Revolving loans', 'Cash loans'],
        'CODE_GENDER':    ['M', 'F', 'M'],
        'NAME_INCOME_TYPE': ['Working', 'Commercial associate', 'Working'],
        'NAME_EDUCATION_TYPE': ['Secondary', 'Higher education', 'Secondary'],
        'NAME_FAMILY_STATUS': ['Single', 'Married', 'Single'],
        'REGION_RATING_CLIENT': [2, 1, 3],
        'REG_CITY_NOT_WORK_CITY': [0, 1, 0],
        'FLAG_OWN_CAR':   ['N', 'Y', 'N'],
        'FLAG_OWN_REALTY': ['Y', 'N', 'Y'],
    })


def test_income_features_created(sample_df):
    result = income_regularity_features(sample_df)
    assert 'loan_to_income' not in result.columns  # that's a different function
    assert 'age_years' in result.columns
    assert 'employment_ratio' in result.columns
    assert 'is_currently_employed' in result.columns


def test_loan_burden_features(sample_df):
    result = loan_burden_features(sample_df)
    assert 'loan_to_income' in result.columns
    assert 'annuity_to_income' in result.columns
    assert (result['loan_to_income'] > 0).all()


def test_thin_file_flag(sample_df):
    result = thin_file_flag(sample_df)
    assert 'is_thin_file' in result.columns
    # Row 1 (index 1) has all EXT_SOURCE as NaN -> should be thin-file
    assert result.loc[1, 'is_thin_file'] == 1
    # Row 0 has EXT_SOURCE_1 and EXT_SOURCE_2 -> not thin-file
    assert result.loc[0, 'is_thin_file'] == 0


def test_no_data_leakage(sample_df):
    result = build_all_features(sample_df)
    # TARGET should not appear in new feature columns
    new_cols = [c for c in result.columns if c not in sample_df.columns]
    assert 'TARGET' not in new_cols


def test_no_infinite_values(sample_df):
    result = build_all_features(sample_df)
    numeric = result.select_dtypes(include='number')
    assert not np.isinf(numeric.values).any(), "Infinite values found in features"
