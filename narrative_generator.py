"""
Phase 4 — Reasoning / Narrative Layer (Template-Based, Zero-Cost)

Combines Phase 2 (rule engine reasons) + Phase 3 (ML anomaly scores)
+ account context into ONE coherent, analyst-readable explanation per
flagged transaction. No LLM, no API — pure Python string templates.

Design principle: every sentence in the narrative must trace back to
an actual computed signal (a rule that fired, a probability score, an
account attribute) — never a generic filler sentence. This is what
separates a real explainability layer from a cosmetic one. An analyst
reading this should be able to verify every claim against the
underlying data.
"""
import pandas as pd
import numpy as np


def risk_tier(score):
    """Converts a 0-1 combined risk score into a human risk tier —
    analysts think in tiers (LOW/MEDIUM/HIGH/CRITICAL), not raw floats."""
    if score >= 0.75:
        return "CRITICAL"
    elif score >= 0.5:
        return "HIGH"
    elif score >= 0.25:
        return "MEDIUM"
    else:
        return "LOW"


def build_narrative(row, rule_reasons, account_lookup):
    """
    Builds one explanation string for a single flagged transaction.
    rule_reasons: list of reason strings from Phase 2's rule engine
                  for this specific transaction (can be empty if only
                  ML flagged it).
    account_lookup: dict of account_id -> account info (risk_category,
                     account_type, account_opened) for context.
    """
    parts = []

    sender_info = account_lookup.get(row["sender_account"], {})
    sender_risk = sender_info.get("risk_category", "UNKNOWN")
    sender_type = sender_info.get("account_type", "unknown")

    # --- Opening line: what triggered this alert ---
    if rule_reasons:
        parts.append(f"Flagged by rule engine: {'; '.join(rule_reasons)}.")
    if row.get("xgb_predicted", False):
        prob = row.get("xgb_probability", None)
        if prob is not None:
            parts.append(f"ML model (XGBoost) independently assessed this transaction as "
                         f"{prob*100:.0f}% likely suspicious based on learned transaction patterns.")
    elif row.get("ml_flagged", False):
        parts.append("Flagged by unsupervised anomaly model (Isolation Forest) as a statistical "
                     "outlier relative to this account's historical behavior.")

    if not parts:
        parts.append("No individual rule or model flag — included for reference only.")

    # --- Account context: why this account's risk profile matters ---
    parts.append(
        f"Sender account is a {sender_type} account with {sender_risk} KYC risk rating."
    )

    # --- Amount context ---
    amount = row["amount"]
    parts.append(f"Transaction amount: Rs.{amount:,.0f}.")

    return " ".join(parts)


def generate_narratives():
    # Load all signal sources
    txns = pd.read_csv("transactions_with_ml_scores.csv", parse_dates=["txn_timestamp"])
    rule_flags = pd.read_csv("rule_engine_flags.csv", parse_dates=["txn_timestamp"])
    accounts = pd.read_csv("accounts.csv")

    # Try to bring in XGBoost test-set predictions if available (only
    # covers the most recent 30% — that's expected, XGBoost was only
    # evaluated on the held-out test set, not the full dataset).
    try:
        xgb_results = pd.read_csv("xgboost_test_results.csv", parse_dates=["txn_timestamp"])
        xgb_lookup = xgb_results.set_index(
            ["txn_timestamp", "sender_account", "receiver_account", "amount"]
        )[["xgb_predicted", "xgb_probability"]].to_dict("index")
    except FileNotFoundError:
        xgb_lookup = {}

    account_lookup = accounts.set_index("account_id")[
        ["account_type", "risk_category"]
    ].to_dict("index")

    # Group rule reasons by transaction key, since one transaction can
    # trigger multiple rules (e.g. both STRUCTURING and VELOCITY).
    rule_reasons_by_txn = {}
    for _, r in rule_flags.iterrows():
        key = (r["txn_timestamp"], r["sender_account"], r["receiver_account"], r["amount"])
        rule_reasons_by_txn.setdefault(key, []).append(f"[{r['rule_flag']}] {r['reason']}")

    # Only generate narratives for transactions that were flagged by
    # SOMETHING (rule engine OR either ML model) — narrating every
    # normal transaction would be noise, not signal.
    flagged_keys = set(rule_reasons_by_txn.keys())
    ml_flagged_txns = txns[txns["ml_flagged"] == True]

    records = []
    all_flagged = pd.concat([
        txns[txns.apply(
            lambda r: (r["txn_timestamp"], r["sender_account"], r["receiver_account"], r["amount"]) in flagged_keys,
            axis=1
        )],
        ml_flagged_txns
    ]).drop_duplicates(subset=["txn_timestamp", "sender_account", "receiver_account", "amount"])

    for _, row in all_flagged.iterrows():
        key = (row["txn_timestamp"], row["sender_account"], row["receiver_account"], row["amount"])
        reasons = rule_reasons_by_txn.get(key, [])
        xgb_info = xgb_lookup.get(key, {})
        row_dict = row.to_dict()
        row_dict.update(xgb_info)

        # Simple combined risk score: weighted blend of rule-hit count,
        # ML anomaly flag, and XGBoost probability (when available).
        # This is intentionally transparent/interpretable rather than
        # another black-box model — an auditor should be able to
        # recompute it by hand.
        rule_component = min(len(reasons) * 0.25, 0.5)  # cap rules' contribution at 0.5
        ml_component = 0.25 if row_dict.get("ml_flagged") else 0
        xgb_component = xgb_info.get("xgb_probability", 0) * 0.5 if xgb_info else 0
        combined_score = min(rule_component + ml_component + xgb_component, 1.0)

        narrative = build_narrative(row_dict, reasons, account_lookup)

        records.append({
            "txn_timestamp": row["txn_timestamp"],
            "sender_account": row["sender_account"],
            "receiver_account": row["receiver_account"],
            "amount": row["amount"],
            "is_suspicious_ground_truth": row["is_suspicious"],
            "pattern_type_ground_truth": row.get("pattern_type"),
            "rule_flags_count": len(reasons),
            "ml_flagged": row_dict.get("ml_flagged", False),
            "xgb_predicted": row_dict.get("xgb_predicted", None),
            "combined_risk_score": round(combined_score, 3),
            "risk_tier": risk_tier(combined_score),
            "explanation": narrative,
        })

    result_df = pd.DataFrame(records)
    result_df = result_df.sort_values("combined_risk_score", ascending=False).reset_index(drop=True)
    return result_df


if __name__ == "__main__":
    narratives_df = generate_narratives()

    print(f"Generated narratives for {len(narratives_df)} flagged transactions.\n")
    print("Risk tier distribution:")
    print(narratives_df["risk_tier"].value_counts())

    print("\n=== Sample: Top 5 highest-risk alerts ===\n")
    for _, row in narratives_df.head(5).iterrows():
        print(f"[{row['risk_tier']}] Score: {row['combined_risk_score']} | "
              f"{row['sender_account']} -> {row['receiver_account']} | Rs.{row['amount']:,.0f}")
        print(f"  {row['explanation']}")
        print(f"  (Ground truth: {'SUSPICIOUS - ' + str(row['pattern_type_ground_truth']) if row['is_suspicious_ground_truth'] else 'normal'})\n")

    narratives_df.to_csv("alert_narratives.csv", index=False)
    print("Saved -> alert_narratives.csv")
