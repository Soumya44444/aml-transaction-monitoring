"""
Phase 3, Step A — Feature Engineering

Turns raw transactions into numeric features an ML model can learn
from. This is the most important file in Phase 3 — a model is only
as good as its features, and these are chosen specifically to catch
what your 4 rules (Phase 2) DON'T explicitly check for:

- Rules check: fixed thresholds, fixed windows, fixed counts
- ML should catch: relative/contextual weirdness — e.g. an account
  suddenly transacting 10x its historical average, or an account
  whose activity looks statistically unlike the rest of the
  population, even if no single rule threshold was crossed

Features are computed PER TRANSACTION but many are relative to that
sender account's own history — this "self-relative" framing is what
lets the model catch account-specific behavioral shifts, not just
population-wide statistical outliers.
"""
import pandas as pd
import numpy as np


def engineer_features(df):
    df = df.sort_values("txn_timestamp").reset_index(drop=True)
    df["hour"] = df["txn_timestamp"].dt.hour
    df["day_of_week"] = df["txn_timestamp"].dt.dayofweek
    df["is_night"] = df["hour"].apply(lambda h: 1 if h < 6 or h >= 23 else 0)

    # --- Per-sender historical aggregates (as of each transaction) ---
    # These use expanding windows so each transaction only "knows" the
    # past, not the future — avoids leaking information a real-time
    # detection system wouldn't have at the moment of the transaction.
    df["sender_txn_seq"] = df.groupby("sender_account").cumcount()  # 0 = sender's 1st ever txn
    df["sender_running_mean_amt"] = (
        df.groupby("sender_account")["amount"]
        .apply(lambda s: s.shift().expanding().mean())
        .reset_index(level=0, drop=True)
    )
    df["sender_running_std_amt"] = (
        df.groupby("sender_account")["amount"]
        .apply(lambda s: s.shift().expanding().std())
        .reset_index(level=0, drop=True)
    )
    # Fill early transactions (no history yet) with the transaction's own amount
    # so the deviation feature below is 0 rather than NaN.
    df["sender_running_mean_amt"] = df["sender_running_mean_amt"].fillna(df["amount"])
    df["sender_running_std_amt"] = df["sender_running_std_amt"].fillna(0)

    # How many standard deviations this transaction is from the sender's
    # own historical average — the core "does this look like THIS
    # account's normal behavior" signal.
    df["amount_zscore_vs_sender_history"] = (
        (df["amount"] - df["sender_running_mean_amt"]) /
        df["sender_running_std_amt"].replace(0, 1)  # avoid div-by-zero
    )

    # --- 24h rolling activity features per sender ---
    # Computed via a manual loop-free approach using merge_asof-style
    # windowing would be more complex; for clarity and correctness at
    # this dataset size, we use groupby + rolling on time.
    df = df.set_index("txn_timestamp")
    txn_count_24h = (
        df.groupby("sender_account")["amount"]
        .rolling("24h").count()
        .reset_index(level=0, drop=True)
    )
    receiver_diversity_24h = (
        df.assign(receiver_code=df["receiver_account"].astype("category").cat.codes)
        .groupby("sender_account")["receiver_code"]
        .rolling("24h").apply(lambda x: pd.Series(x).nunique(), raw=False)
        .reset_index(level=0, drop=True)
    )
    df = df.reset_index()
    df["sender_txn_count_24h"] = txn_count_24h.values
    df["sender_receiver_diversity_24h"] = receiver_diversity_24h.values

    # --- Account-level static features (risk tier, account age at txn time) ---
    df["account_age_days_at_txn"] = (
        df["txn_timestamp"] - pd.to_datetime(df["sender_account_opened"])
    ).dt.days if "sender_account_opened" in df.columns else 0

    # --- Encode categorical features numerically ---
    df["txn_type_encoded"] = df["txn_type"].astype("category").cat.codes
    df["channel_encoded"] = df["channel"].astype("category").cat.codes

    return df


FEATURE_COLUMNS = [
    "amount",
    "hour",
    "day_of_week",
    "is_night",
    "sender_txn_seq",
    "amount_zscore_vs_sender_history",
    "sender_txn_count_24h",
    "sender_receiver_diversity_24h",
    "txn_type_encoded",
    "channel_encoded",
]


if __name__ == "__main__":
    df = pd.read_csv("all_transactions.csv", parse_dates=["txn_timestamp"])
    print(f"Loaded {len(df)} transactions.")

    featured = engineer_features(df)
    featured.to_csv("transactions_with_features.csv", index=False)

    print(f"\nEngineered features -> transactions_with_features.csv")
    print(f"\nFeature columns: {FEATURE_COLUMNS}")
    print("\nSample of engineered features:")
    print(featured[["txn_timestamp", "sender_account", "amount"] + FEATURE_COLUMNS].head(10))
    print("\nFeature summary stats:")
    print(featured[FEATURE_COLUMNS].describe())
