# Project 3 — Explainable Credit Risk Model for Thin-File Borrowers

## The Business Problem (read this first)

### Context

India has 1.4 billion people. Only about 220 million have a CIBIL score — the credit bureau score Indian banks use to decide loan approvals. Everyone else is **credit-invisible**: no score, no history, automatic rejection from formal lenders.

These 1+ billion people aren't financially irresponsible. They're farmers, gig workers, street vendors, first-time earners — people who pay rent on time, recharge their phones every month, send UPI transfers daily. They have financial behaviour. They just don't have a *record* in the system traditional banks look at.

The result: they're pushed toward moneylenders charging 40–60% annual interest, or they go without credit entirely. A farmer can't buy seeds. A vendor can't buy stock. A family can't handle a medical emergency.

### What's changing — the RBI Account Aggregator (AA) framework

In 2021, the Reserve Bank of India launched the **Account Aggregator framework** — a consent-based data-sharing system where individuals can securely share their financial data (bank statements, insurance, GST filings, UPI history) with any licensed lender. As of 2024, over 50 banks and NBFCs are live on the AA network.

This is the legal infrastructure that makes alternative data credit scoring *possible* at scale. Your model is the ML layer that sits on top of it.

### What your model does

You build a credit scoring system that:
1. Takes **alternative data features** (transaction regularity, utility payments, UPI behaviour) instead of CIBIL history
2. Predicts **probability of default** for a loan applicant
3. Generates a **SHAP-based plain-language explanation** of the decision — so a loan officer (or the applicant) understands *why* they were approved or declined
4. Exposes the model via a **Streamlit app** where a loan officer enters applicant data and gets a score + explanation

### Why explainability matters here

In consulting, a black-box model that says "rejected" is a liability. The RBI's Fair Practices Code requires lenders to communicate the reason for rejection. SHAP lets you say:

> "Application declined primarily because: irregular monthly income pattern (−0.31 impact), no utility bill payment history found (−0.18 impact), average UPI transaction value below segment threshold (−0.12 impact)."

That's a model you can deploy in a regulated environment. That's what WWT builds for clients.

### Business impact framing (for your resume/interviews)

- India's MSME credit gap: ~₹25 lakh crore (RBI estimate)
- A 1% improvement in approval rate for thin-file borrowers = thousands of families with access to formal credit
- Reduced NPA (non-performing asset) risk for the lender through better risk stratification
- Regulatory compliance built-in via explainability

---

## Project Structure

```
project3_credit_risk/
├── data/
│   ├── raw/                    # Original downloaded datasets (never modify)
│   ├── processed/              # Cleaned, feature-engineered datasets
│   └── synthetic/              # SDV-generated thin-file profiles
├── notebooks/
│   ├── 01_eda.ipynb            # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_explainability.ipynb # SHAP analysis
│   └── 05_business_story.ipynb # Final narrative + charts for write-up
├── src/
│   ├── __init__.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── build_features.py   # All feature engineering functions
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py            # Training pipeline
│   │   └── predict.py          # Inference functions
│   └── explainability/
│       ├── __init__.py
│       └── shap_utils.py       # SHAP waterfall, summary plots
├── app/
│   ├── streamlit_app.py        # Main Streamlit UI
│   └── assets/                 # Logo, CSS overrides
├── tests/
│   ├── test_features.py
│   └── test_model.py
├── docs/
│   └── business_writeup.md     # 1-page executive summary template
├── models/                     # Saved model artifacts (.pkl, .json)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Step-by-Step Build Guide

### Phase 1 — Data (Days 1–3)

**Step 1: Get the dataset**

Use the Home Credit Default Risk dataset from Kaggle.
URL: https://www.kaggle.com/competitions/home-credit-default-risk/data

Download `application_train.csv` and `application_test.csv`. Place in `data/raw/`.

This dataset has ~300k loan applicants, many with no external credit score — perfect proxy for thin-file borrowers.

**Step 2: Run EDA in `notebooks/01_eda.ipynb`**

Answer these specific business questions in your EDA (not just "plot distributions"):
- What % of applicants have no external credit score? (column: `EXT_SOURCE_1/2/3` — NaN = no bureau score)
- Do income-regularity features correlate with default differently for bureau vs non-bureau applicants?
- What is the class imbalance? (TARGET column: 1 = defaulted)
- Which income types / occupation types have the highest default rates?

Key code to start:
```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data/raw/application_train.csv')
print(df['TARGET'].value_counts(normalize=True))  # Check imbalance
thin_file = df[df[['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']].isna().all(axis=1)]
print(f"Thin-file applicants: {len(thin_file)} ({len(thin_file)/len(df)*100:.1f}%)")
```

### Phase 2 — Feature Engineering (Days 4–6)

File: `src/features/build_features.py`

Create these feature groups (each group = one function):

```python
def income_regularity_features(df):
    """
    Proxy for UPI/transaction regularity using available columns.
    AMT_INCOME_TOTAL, DAYS_EMPLOYED, DAYS_BIRTH
    """
    df['income_per_day_employed'] = df['AMT_INCOME_TOTAL'] / (df['DAYS_EMPLOYED'].abs() + 1)
    df['age_years'] = df['DAYS_BIRTH'].abs() / 365
    df['employment_ratio'] = df['DAYS_EMPLOYED'].abs() / (df['DAYS_BIRTH'].abs() + 1)
    return df

def loan_to_income_features(df):
    df['loan_to_income'] = df['AMT_CREDIT'] / (df['AMT_INCOME_TOTAL'] + 1)
    df['annuity_to_income'] = df['AMT_ANNUITY'] / (df['AMT_INCOME_TOTAL'] + 1)
    return df

def thin_file_flag(df):
    """Flag applicants with no external credit scores"""
    df['is_thin_file'] = (
        df[['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']].isna().all(axis=1)
    ).astype(int)
    return df
```

### Phase 3 — Synthetic Thin-File Data (Days 5–7)

This is what makes your project unique. Install SDV and generate synthetic profiles
for applicants who have zero bureau history.

```bash
pip install sdv
```

```python
from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata

# Filter to thin-file applicants only
thin_df = df[df['is_thin_file'] == 1].copy()

metadata = SingleTableMetadata()
metadata.detect_from_dataframe(thin_df)

synthesizer = GaussianCopulaSynthesizer(metadata)
synthesizer.fit(thin_df)
synthetic_data = synthesizer.sample(num_rows=5000)
synthetic_data.to_csv('data/synthetic/thin_file_profiles.csv', index=False)
```

### Phase 4 — Model Training (Days 7–10)

File: `src/models/train.py`

```python
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import pickle

# Always use StratifiedKFold for imbalanced data
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    class_weight='balanced',   # handles imbalance
    random_state=42,
    n_jobs=-1
)

# Train with cross-validation
oof_preds = np.zeros(len(X_train))
for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
    model.fit(
        X_train.iloc[train_idx], y_train.iloc[train_idx],
        eval_set=[(X_train.iloc[val_idx], y_train.iloc[val_idx])],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
    )
    oof_preds[val_idx] = model.predict_proba(X_train.iloc[val_idx])[:, 1]

print(f"CV AUROC: {roc_auc_score(y_train, oof_preds):.4f}")

# Save model
with open('models/lgbm_credit_model.pkl', 'wb') as f:
    pickle.dump(model, f)
```

### Phase 5 — SHAP Explainability (Days 10–12)

File: `src/explainability/shap_utils.py`

```python
import shap
import matplotlib.pyplot as plt

def explain_prediction(model, X_instance, feature_names):
    """
    Generate a waterfall plot explaining a single prediction.
    X_instance: single row DataFrame
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_instance)

    # Waterfall plot for one applicant
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[1][0],
            base_values=explainer.expected_value[1],
            data=X_instance.iloc[0],
            feature_names=feature_names
        )
    )

def plain_language_explanation(shap_values, feature_names, top_n=3):
    """
    Convert SHAP values into human-readable decline/approve reasons.
    Returns a list of strings for display in Streamlit.
    """
    pairs = sorted(zip(shap_values, feature_names), key=lambda x: abs(x[0]), reverse=True)
    reasons = []
    for val, feat in pairs[:top_n]:
        direction = "increased risk" if val > 0 else "reduced risk"
        reasons.append(f"• {feat.replace('_',' ').title()}: {direction} (impact: {val:+.3f})")
    return reasons
```

### Phase 6 — Streamlit App (Days 12–15)

File: `app/streamlit_app.py`

The app should have:
1. Sidebar: input sliders for applicant features (income, loan amount, employment years, etc.)
2. Main panel: credit score (0–100), risk category (Low/Medium/High), approve/decline recommendation
3. Explanation section: top 3 SHAP reasons in plain English
4. A "Compare thin-file vs bureau applicant" toggle

### Phase 7 — Business Write-up (Day 15)

File: `docs/business_writeup.md`

Use this structure:
- Problem: X% of Indians are credit-invisible, pushed to informal lenders at 40–60% interest
- Your approach: alternative data features + LightGBM + SHAP explainability
- Results: AUROC of X, false rejection rate reduced by Y% vs CIBIL-only baseline
- Recommendation: deploy as AA-framework middleware for NBFCs serving tier-2/3 cities
- Limitations: synthetic data used for thin-file profiles; real AA data would improve accuracy

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Key Concepts to Study Alongside Building

- **AUROC**: Why it's better than accuracy for imbalanced data — google "AUROC explained intuitively"
- **SHAP TreeExplainer**: Read https://christophm.github.io/interpretable-ml-book/shap.html
- **Class imbalance**: Why `class_weight='balanced'` matters — what happens without it
- **Probability calibration**: After training, check if predicted probabilities are well-calibrated with a reliability diagram
- **RBI Account Aggregator**: Read the official RBI circular for context — search "RBI Account Aggregator framework NBFC"
