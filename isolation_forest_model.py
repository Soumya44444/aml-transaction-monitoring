"""
Phase 3, Step B — Isolation Forest Anomaly Detection

Isolation Forest is UNSUPERVISED — it never sees the is_suspicious
label during training. It works by randomly partitioning the feature
space; genuinely anomalous points get "isolated" into their own
partition in fewer random splits than normal points (outliers are, by
definition, easier to separate from the crowd). The output is an
anomaly score per transaction — more negative = more anomalous.

We use is_suspicious ONLY for evaluation afterward (checking whether
what the model flagged as anomalous actually overlaps with known
suspicious activity) — never for training. This mirrors a real
production scenario, where you often don't have labeled fraud to
train on and must rely on unsupervised detection, later validated
against whatever labeled data does exist.
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from feature_engineering import FEATURE_COLUMNS

CONTAMINATION = 0.03  # our prior: expect ~3% of transactions to be anomalous
                       # (close to, but not exactly, our known 2.34% — in a
                       # real deployment you wouldn't know the true rate,
                       # this is an informed estimate, not a cheat)


def run_isolation_forest(df):
    X = df[FEATURE_COLUMNS].copy()
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)  # z-score can be inf if std=0

    # Isolation Forest is scale-sensitive-ish (less so than distance-based
    # methods, but standardizing still helps when features have very
    # different ranges, e.g. amount in lakhs vs hour 0-23).
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)

    df["anomaly_score"] = model.decision_function(X_scaled)  # higher = more normal
    df["ml_flagged"] = model.predict(X_scaled) == -1  # -1 = anomaly, 1 = normal

    return df, model, scaler


def evaluate_against_ground_truth(df):
    """
    Cross-check ML flags against the known is_suspicious labels.
    This is NOT how the model was trained — it's a post-hoc sanity
    check, same spirit as backtesting the rule engine in Phase 2.
    """
    tp = ((df["ml_flagged"]) & (df["is_suspicious"])).sum()
    fp = ((df["ml_flagged"]) & (~df["is_suspicious"])).sum()
    fn = ((~df["ml_flagged"]) & (df["is_suspicious"])).sum()
    tn = ((~df["ml_flagged"]) & (~df["is_suspicious"])).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print("\n=== ML MODEL vs GROUND TRUTH (post-hoc evaluation only) ===")
    print(f"True Positives  (correctly flagged suspicious): {tp}")
    print(f"False Positives (flagged but actually normal):  {fp}")
    print(f"False Negatives (missed actual suspicious):     {fn}")
    print(f"True Negatives  (correctly left alone):          {tn}")
    print(f"\nPrecision: {precision:.3f}  (of what we flagged, % actually suspicious)")
    print(f"Recall:    {recall:.3f}  (of actual suspicious, % we caught)")
    print(f"F1 Score:  {f1:.3f}")

    print("\nBy pattern type — recall breakdown (which typologies does unsupervised ML catch best?):")
    for pattern in df[df["is_suspicious"]]["pattern_type"].unique():
        subset = df[df["pattern_type"] == pattern]
        caught = subset["ml_flagged"].sum()
        total = len(subset)
        print(f"  {pattern}: {caught}/{total} caught ({caught/total*100:.1f}%)")


if __name__ == "__main__":
    df = pd.read_csv("transactions_with_features.csv", parse_dates=["txn_timestamp"])
    print(f"Loaded {len(df)} transactions with engineered features.\n")

    df, model, scaler = run_isolation_forest(df)

    print(f"ML flagged {df['ml_flagged'].sum()} transactions as anomalous "
          f"({df['ml_flagged'].sum()/len(df)*100:.2f}% of dataset)")

    evaluate_against_ground_truth(df)

    df.to_csv("transactions_with_ml_scores.csv", index=False)
    print("\nSaved -> transactions_with_ml_scores.csv")
