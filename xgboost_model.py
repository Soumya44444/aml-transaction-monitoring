"""
Phase 3, Step C — XGBoost Supervised Model

Unlike Isolation Forest, this model TRAINS on the is_suspicious label
directly. This is the more realistic production scenario once you
have some confirmed fraud history to learn from (e.g. past
analyst-confirmed alerts).

Critical design choice: TIME-BASED split, not random shuffling.
- Train on the first 70% of transactions chronologically
- Test on the last 30%
This mimics real deployment: you can only ever train on the past and
must generalize to the future. A random shuffle split would let rows
from the same day/pattern-injection window leak between train and
test, artificially inflating scores — a common mistake that produces
metrics that don't hold up in production. This is worth explaining
in an interview: "why not random split" is the correct real-world
answer, not a decorative choice.
"""
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

from feature_engineering import FEATURE_COLUMNS


def time_based_split(df, train_frac=0.7):
    df = df.sort_values("txn_timestamp").reset_index(drop=True)
    split_idx = int(len(df) * train_frac)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    return train_df, test_df


def train_xgboost(train_df):
    X_train = train_df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    y_train = train_df["is_suspicious"].astype(int)

    # scale_pos_weight compensates for class imbalance (suspicious is
    # only ~2-3% of data) — without this, the model would learn to
    # just predict "normal" every time and still be ~97% "accurate"
    # while being useless. This is the single most important line in
    # this file for a realistic fraud-detection setup.
    n_normal = (y_train == 0).sum()
    n_suspicious = (y_train == 1).sum()
    scale_pos_weight = n_normal / n_suspicious

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_xgboost(model, test_df):
    X_test = test_df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    y_test = test_df["is_suspicious"].astype(int)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print("=== XGBOOST (SUPERVISED) — TEST SET RESULTS ===")
    print(f"Test set size: {len(test_df)} transactions (most recent 30%, time-based split)")
    print(f"True Positives:  {tp}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Negatives:  {tn}")
    print(f"\nPrecision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 Score:  {f1:.3f}")

    test_df = test_df.copy()
    test_df["xgb_predicted"] = y_pred.astype(bool)
    test_df["xgb_probability"] = y_proba

    print("\nBy pattern type — recall breakdown on test set:")
    for pattern in test_df[test_df["is_suspicious"]]["pattern_type"].dropna().unique():
        subset = test_df[test_df["pattern_type"] == pattern]
        caught = subset["xgb_predicted"].sum()
        total = len(subset)
        pct = caught / total * 100 if total > 0 else 0
        print(f"  {pattern}: {caught}/{total} caught ({pct:.1f}%)")

    return test_df


def feature_importance_report(model):
    importances = model.feature_importances_
    ranked = sorted(zip(FEATURE_COLUMNS, importances), key=lambda x: -x[1])
    print("\n=== FEATURE IMPORTANCE (what the model actually learned to rely on) ===")
    for feat, imp in ranked:
        print(f"  {feat}: {imp:.4f}")


if __name__ == "__main__":
    df = pd.read_csv("transactions_with_features.csv", parse_dates=["txn_timestamp"])
    print(f"Loaded {len(df)} transactions with engineered features.\n")

    train_df, test_df = time_based_split(df)
    print(f"Train set: {len(train_df)} transactions ({train_df['is_suspicious'].sum()} suspicious)")
    print(f"Test set:  {len(test_df)} transactions ({test_df['is_suspicious'].sum()} suspicious)\n")

    model = train_xgboost(train_df)
    test_results = evaluate_xgboost(model, test_df)
    feature_importance_report(model)

    test_results.to_csv("xgboost_test_results.csv", index=False)
    print("\nSaved -> xgboost_test_results.csv")
