"""
Phase 2 — Rule-Based Detection Engine

Four independent, auditable rules. Each returns a DataFrame of
(txn_id-equivalent row index, rule_name, reason) for every transaction
it flags. Kept separate on purpose — Phase 6 backtesting needs to
evaluate each rule's own precision/recall before we trust the
combined system, and a real compliance officer needs to know exactly
which rule fired and why for any given alert (auditability).

Threshold reference: ₹10,00,000 (₹10L) is the PMLA/FIU-IND Cash
Transaction Report (CTR) threshold — transactions at or above this
must be reported. Structuring is specifically defined as deliberately
staying under this threshold to avoid the reporting obligation.
"""
import pandas as pd

CTR_THRESHOLD = 1_000_000          # ₹10L — mandatory reporting line
STRUCTURING_WINDOW_HOURS = 72      # look-back window for grouped deposits
STRUCTURING_MIN_COUNT = 3          # min transactions to call it a pattern
STRUCTURING_SUM_THRESHOLD = 900_000  # cumulative sum that starts to look deliberate

VELOCITY_WINDOW_HOURS = 24
VELOCITY_MIN_COUNT = 6             # more than N transactions/24h from one account is unusual

FANOUT_WINDOW_HOURS = 6
FANOUT_MIN_RECIPIENTS = 5          # one sender, N+ distinct receivers, short window


def rule_ctr_threshold(df):
    """Rule 1: any single transaction at/above the ₹10L CTR threshold."""
    flagged = df[df["amount"] >= CTR_THRESHOLD].copy()
    flagged["rule_flag"] = "CTR_THRESHOLD"
    flagged["reason"] = flagged["amount"].apply(
        lambda a: f"Single transaction of Rs.{a:,.0f} meets/exceeds Rs.10L CTR reporting threshold"
    )
    return flagged[["txn_timestamp", "sender_account", "receiver_account", "amount", "rule_flag", "reason"]]


def rule_structuring(df):
    """
    Rule 2: same sender->receiver pair making 3+ deposits within a
    72-hour window that cumulatively approach/exceed 9L, with each
    individual transaction kept under the 10L threshold.
    """
    flagged_rows = []
    grouped = df.groupby(["sender_account", "receiver_account"])

    for (sender, receiver), group in grouped:
        group = group.sort_values("txn_timestamp")
        if len(group) < STRUCTURING_MIN_COUNT:
            continue

        # sliding window check
        for i in range(len(group)):
            window_start = group.iloc[i]["txn_timestamp"]
            window_end = window_start + pd.Timedelta(hours=STRUCTURING_WINDOW_HOURS)
            window_txns = group[(group["txn_timestamp"] >= window_start) & (group["txn_timestamp"] <= window_end)]

            if len(window_txns) >= STRUCTURING_MIN_COUNT:
                total = window_txns["amount"].sum()
                all_under_ctr = (window_txns["amount"] < CTR_THRESHOLD).all()
                if total >= STRUCTURING_SUM_THRESHOLD and all_under_ctr:
                    for _, row in window_txns.iterrows():
                        flagged_rows.append({
                            "txn_timestamp": row["txn_timestamp"],
                            "sender_account": sender,
                            "receiver_account": receiver,
                            "amount": row["amount"],
                            "rule_flag": "STRUCTURING",
                            "reason": f"{len(window_txns)} deposits totaling Rs.{total:,.0f} within {STRUCTURING_WINDOW_HOURS}h, each under CTR threshold"
                        })

    flagged = pd.DataFrame(flagged_rows).drop_duplicates(
        subset=["txn_timestamp", "sender_account", "receiver_account", "amount"]
    )
    return flagged


def rule_velocity(df):
    """
    Rule 3: an account (as sender) makes an unusually high number of
    outgoing transactions within a 24-hour window. High frequency is
    itself a signal independent of individual amounts.
    """
    flagged_rows = []
    grouped = df.groupby("sender_account")

    for sender, group in grouped:
        group = group.sort_values("txn_timestamp")
        if len(group) < VELOCITY_MIN_COUNT:
            continue

        for i in range(len(group)):
            window_start = group.iloc[i]["txn_timestamp"]
            window_end = window_start + pd.Timedelta(hours=VELOCITY_WINDOW_HOURS)
            window_txns = group[(group["txn_timestamp"] >= window_start) & (group["txn_timestamp"] <= window_end)]

            if len(window_txns) >= VELOCITY_MIN_COUNT:
                for _, row in window_txns.iterrows():
                    flagged_rows.append({
                        "txn_timestamp": row["txn_timestamp"],
                        "sender_account": sender,
                        "receiver_account": row["receiver_account"],
                        "amount": row["amount"],
                        "rule_flag": "VELOCITY",
                        "reason": f"{len(window_txns)} outgoing transactions within {VELOCITY_WINDOW_HOURS}h — unusual frequency"
                    })

    flagged = pd.DataFrame(flagged_rows).drop_duplicates(
        subset=["txn_timestamp", "sender_account", "receiver_account", "amount"]
    )
    return flagged


def rule_fanout(df):
    """
    Rule 4: one sender transacting with many DISTINCT receivers within
    a short window (smurfing signature). This is the rule velocity
    alone would miss if amounts/receiver-diversity aren't checked
    together — frequency alone isn't enough, it must be paired with
    receiver diversity to distinguish smurfing from e.g. a business
    account paying routine, repeat vendors.
    """
    flagged_rows = []
    grouped = df.groupby("sender_account")

    for sender, group in grouped:
        group = group.sort_values("txn_timestamp")
        if group["receiver_account"].nunique() < FANOUT_MIN_RECIPIENTS:
            continue

        for i in range(len(group)):
            window_start = group.iloc[i]["txn_timestamp"]
            window_end = window_start + pd.Timedelta(hours=FANOUT_WINDOW_HOURS)
            window_txns = group[(group["txn_timestamp"] >= window_start) & (group["txn_timestamp"] <= window_end)]
            distinct_receivers = window_txns["receiver_account"].nunique()

            if distinct_receivers >= FANOUT_MIN_RECIPIENTS:
                for _, row in window_txns.iterrows():
                    flagged_rows.append({
                        "txn_timestamp": row["txn_timestamp"],
                        "sender_account": sender,
                        "receiver_account": row["receiver_account"],
                        "amount": row["amount"],
                        "rule_flag": "FANOUT",
                        "reason": f"{distinct_receivers} distinct recipients within {FANOUT_WINDOW_HOURS}h — smurfing-pattern fan-out"
                    })

    flagged = pd.DataFrame(flagged_rows).drop_duplicates(
        subset=["txn_timestamp", "sender_account", "receiver_account", "amount"]
    )
    return flagged


def run_all_rules(df):
    """Runs all 4 rules and returns a combined, deduplicated alert set
    (one row per transaction+rule that fired — a transaction can
    trigger multiple rules, which is itself a risk signal)."""
    results = {
        "CTR_THRESHOLD": rule_ctr_threshold(df),
        "STRUCTURING": rule_structuring(df),
        "VELOCITY": rule_velocity(df),
        "FANOUT": rule_fanout(df),
    }
    all_flags = pd.concat(results.values(), ignore_index=True)
    return results, all_flags


if __name__ == "__main__":
    df = pd.read_csv("all_transactions.csv", parse_dates=["txn_timestamp"])
    print(f"Loaded {len(df)} transactions for rule evaluation.\n")

    results, all_flags = run_all_rules(df)

    print("=== RULE ENGINE RESULTS ===")
    for rule_name, flagged_df in results.items():
        print(f"{rule_name}: {len(flagged_df)} transactions flagged")

    print(f"\nTotal flags (with duplicates across rules): {len(all_flags)}")
    unique_flagged_txns = all_flags.drop_duplicates(
        subset=["txn_timestamp", "sender_account", "receiver_account", "amount"]
    )
    print(f"Unique transactions flagged by at least one rule: {len(unique_flagged_txns)}")
    print(f"As % of total dataset: {len(unique_flagged_txns)/len(df)*100:.2f}%")

    all_flags.to_csv("rule_engine_flags.csv", index=False)
    print("\nSaved -> rule_engine_flags.csv")
