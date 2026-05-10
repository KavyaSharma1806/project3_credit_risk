"""
src/models/train.py
===================
Training pipeline for the LightGBM credit risk model.
Run from the repo root:
    python src/models/train.py
Or call train_model() from notebooks/03_model_training.ipynb
"""

import os
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.calibration import CalibratedClassifierCV

# ------------------------------------------------------------------
# CONFIG — edit these paths as needed
# ------------------------------------------------------------------
PROCESSED_DATA_PATH = "data/processed/train_features.csv"
MODEL_OUTPUT_PATH   = "models/lgbm_credit_model.pkl"
RANDOM_STATE        = 42
N_FOLDS             = 5


def load_data(path: str):
    df = pd.read_csv(path)
    # TODO: import SELECTED_FEATURES from build_features.py
    # from src.features.build_features import SELECTED_FEATURES
    # X = df[SELECTED_FEATURES]
    X = df.drop(columns=['TARGET', 'SK_ID_CURR'], errors='ignore')
    y = df['TARGET']
    return X, y


def train_model(X, y):
    """
    Cross-validated LightGBM training with early stopping.
    Returns the final model trained on all data + OOF AUROC.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof_preds = np.zeros(len(X))

    # --- Cross-validation loop ---
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        print(f"\n--- Fold {fold + 1} / {N_FOLDS} ---")
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=63,
            class_weight='balanced',   # handles ~91/9 imbalance
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=100),
            ],
        )
        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]

    cv_auroc = roc_auc_score(y, oof_preds)
    print(f"\nCV AUROC: {cv_auroc:.4f}")

    # --- Final model on full data ---
    final_model = lgb.LGBMClassifier(
        n_estimators=model.best_iteration_,  # use best iteration from last fold
        learning_rate=0.05,
        num_leaves=63,
        class_weight='balanced',
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    final_model.fit(X, y)

    # --- Probability calibration ---
    # Makes predicted probabilities more reliable (closer to true frequencies)
    calibrated = CalibratedClassifierCV(final_model, method='isotonic', cv=3)
    calibrated.fit(X, y)

    return calibrated, cv_auroc, oof_preds


def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to {path}")


def load_model(path: str):
    with open(path, 'rb') as f:
        return pickle.load(f)


# ------------------------------------------------------------------
# Run as script
# ------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading data...")
    X, y = load_data(PROCESSED_DATA_PATH)
    print(f"Dataset: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Class balance: {y.value_counts(normalize=True).to_dict()}")

    print("\nTraining model...")
    model, cv_auroc, oof_preds = train_model(X, y)

    print(f"\nFinal CV AUROC: {cv_auroc:.4f}")
    save_model(model, MODEL_OUTPUT_PATH)
