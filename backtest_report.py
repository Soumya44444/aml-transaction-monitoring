"""
Phase 6, Step A — Formal Backtesting Report

Answers the question we set out to answer back in Phase 1: how good
is each detection approach, actually? Computes precision, recall, F1,
and daily alert volume for:
  1. Rule engine alone
  2. Isolation Forest alone (unsupervised)
  3. XGBoost alone (supervised, test set only)
  4. Combined system (rule OR ml_flagged OR xgb_predicted)

This is the metric table that goes in your README/portfolio — it's
the evidence that backs up claims like "combining rules and ML
outperforms either alone," rather than just asserting it.

Alert volume matters as much as precision/recall: a system with
great recall but 500 alerts/day is unusable — no analyst team can
review that. We report daily alert volume so the tradeoff is visible,
not hidden behind accuracy numbers alone.
"""
import pandas as pd
import numpy as np


def compute_metrics(y_true, y_pred, label):
    tp = ((y_pred) & (y_true)).sum()
    fp = ((y_pred) & (~y_true)).sum()
    fn = ((~y_pred) & (y_true)).sum()
    tn = ((~y_pred) & (~y_true)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "approach": label,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1_score": round(f1, 3),
        "total_alerts": int(tp + fp),
    }


def daily_alert_volume(df, flag_col, date_col="txn_timestamp"):
    flagged = df[df[flag_col]]
    if len(flagged) == 0:
        return 0
    days_span = (df[date_col].max() - df[date_col].min()).days or 1
    return round(len(flagged) / days_span, 2)


def run_backtest():
    # Load the full dataset with rule + ML flags already computed
    ml_scores = pd.read_csv("transactions_with_ml_scores.csv", parse_dates=["txn_timestamp"])
    rule_flags = pd.read_csv("rule_engine_flags.csv", parse_dates=["txn_timestamp"])
    xgb_results = pd.read_csv("xgboost_test_results.csv", parse_dates=["txn_timestamp"])

    # Mark which rows the rule engine flagged, matched by natural key
    rule_keys = set(
        zip(rule_flags["txn_timestamp"], rule_flags["sender_account"],
            rule_flags["receiver_account"], rule_flags["amount"])
    )
    ml_scores["rule_flagged"] = ml_scores.apply(
        lambda r: (r["txn_timestamp"], r["sender_account"], r["receiver_account"], r["amount"]) in rule_keys,
        axis=1
    )

    ml_scores["is_suspicious"] = ml_scores["is_suspicious"].astype(bool)
    ml_scores["ml_flagged"] = ml_scores["ml_flagged"].astype(bool)

    results = []

    # 1. Rule engine alone (full dataset)
    results.append(compute_metrics(
        ml_scores["is_suspicious"], ml_scores["rule_flagged"], "Rule Engine Only"
    ))

    # 2. Isolation Forest alone (full dataset, unsupervised)
    results.append(compute_metrics(
        ml_scores["is_suspicious"], ml_scores["ml_flagged"], "Isolation Forest Only"
    ))

    # 3. XGBoost alone (TEST SET ONLY — the only fair comparison, since
    #    XGBoost was trained on the rest; evaluating it on data it saw
    #    during training would be a data leakage error)
    xgb_results["is_suspicious"] = xgb_results["is_suspicious"].astype(bool)
    xgb_results["xgb_predicted"] = xgb_results["xgb_predicted"].astype(bool)
    results.append(compute_metrics(
        xgb_results["is_suspicious"], xgb_results["xgb_predicted"], "XGBoost Only (test set)"
    ))

    # 4. Combined: rule OR ML flagged (full dataset — using Isolation
    #    Forest here since it covers the full dataset; XGBoost combined
    #    view is reported separately on the test set for fairness)
    ml_scores["combined_flagged"] = ml_scores["rule_flagged"] | ml_scores["ml_flagged"]
    results.append(compute_metrics(
        ml_scores["is_suspicious"], ml_scores["combined_flagged"], "Combined: Rules + Isolation Forest"
    ))

    # 5. Combined on test set: rule OR XGBoost (fairest full comparison
    #    of your best-performing detection stack)
    test_set_keys = set(
        zip(xgb_results["txn_timestamp"], xgb_results["sender_account"],
            xgb_results["receiver_account"], xgb_results["amount"])
    )
    xgb_results["rule_flagged"] = xgb_results.apply(
        lambda r: (r["txn_timestamp"], r["sender_account"], r["receiver_account"], r["amount"]) in rule_keys,
        axis=1
    )
    xgb_results["combined_flagged"] = xgb_results["rule_flagged"] | xgb_results["xgb_predicted"]
    results.append(compute_metrics(
        xgb_results["is_suspicious"], xgb_results["combined_flagged"], "Combined: Rules + XGBoost (test set)"
    ))

    metrics_df = pd.DataFrame(results)

    # --- Daily alert volume (full dataset view) ---
    print("=== BACKTESTING REPORT ===\n")
    print(metrics_df.to_string(index=False))

    print("\n=== DAILY ALERT VOLUME (full dataset, ~180 day window) ===")
    print(f"Rule Engine:                  {daily_alert_volume(ml_scores, 'rule_flagged'):.2f} alerts/day")
    print(f"Isolation Forest:             {daily_alert_volume(ml_scores, 'ml_flagged'):.2f} alerts/day")
    print(f"Combined (Rules + IsoForest): {daily_alert_volume(ml_scores, 'combined_flagged'):.2f} alerts/day")

    metrics_df.to_csv("backtest_results.csv", index=False)
    print("\nSaved -> backtest_results.csv")

    return metrics_df


if __name__ == "__main__":
    run_backtest()
