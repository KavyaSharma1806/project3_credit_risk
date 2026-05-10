# Executive Summary — Credit Risk Model for Thin-File Borrowers

**Author**: Kavya Siddh Sharma | IIITV-ICD  
**Date**: [Month Year]  
**GitHub**: https://github.com/KavyaSharma1806/[repo-name]

---

## Problem

Over 1 billion Indians lack a formal CIBIL credit score, making them invisible to traditional lenders.
These applicants are rejected by default — not because they are high risk, but because they have no
recorded financial history. This forces them toward informal moneylenders at 40–60% annual interest.

India's RBI Account Aggregator (AA) framework (2021) now enables consent-based sharing of alternative
financial data — UPI history, bank statements, utility payments — creating an opportunity to score
these applicants fairly using their actual behaviour.

---

## Approach

| Step | What I did | Why |
|------|-----------|-----|
| Data | Home Credit Default Risk dataset (~300k applicants) | Proxy for AA-style alternative data |
| Thin-file identification | EXT_SOURCE NaN = no bureau score | Isolates the target population |
| Synthetic profiles | SDV GaussianCopula | Augments thin-file training samples |
| Model | LightGBM with class_weight='balanced' | Handles 91/9 imbalance, fast, interpretable |
| Explainability | SHAP TreeExplainer | Per-applicant plain-language reasons |
| Calibration | Isotonic regression | Reliable probability estimates |

---

## Results

| Metric | Value |
|--------|-------|
| Cross-validated AUROC | **TODO** |
| AUROC on thin-file subset only | **TODO** |
| False rejection rate vs CIBIL-only baseline | **TODO% reduction** |
| Top predictive feature (SHAP) | **TODO** |

---

## Recommendation

Deploy as middleware on the AA framework for NBFCs (Non-Banking Financial Companies) serving
tier-2 and tier-3 Indian cities. Every NBFC on the AA network can pipe applicant data through
this model to get a real-time score + explanation, replacing blanket rejections with
risk-stratified decisions.

Estimated business impact for a mid-size NBFC (10,000 monthly applications):
- **TODO%** increase in eligible thin-file approvals
- **INR TODO** reduction in annual interest cost for borrowers moved from informal to formal credit
- Full RBI compliance via SHAP-based mandatory decline reasons

---

## Limitations & Next Steps

1. **Synthetic data**: Real AA data would significantly improve thin-file accuracy
2. **Feature proxy**: Home Credit columns are proxies — real UPI/AA features would be more direct
3. **Drift monitoring**: Default rates change with economic conditions — need MLflow + scheduled retraining
4. **Multi-lender ensemble**: Different NBFCs serve different borrower segments; segment-specific models would outperform a single global model
