"""
Phase 5, Step A — Populate the alerts table

Takes Phase 4's narrative output (alert_narratives.csv) and writes it
into the LIVE alerts table in Postgres, linking each alert to its
real txn_id from the transactions table. Up to now, alert_narratives.csv
was a standalone file — this step is what makes alerts a real,
queryable, updatable part of your database, which the dashboard
(Step B) will read from and write analyst feedback back into.

Matching strategy: since alert_narratives.csv doesn't carry txn_id
(it was built from CSV joins, not the DB), we match each alert back
to its transactions row using (timestamp, sender, receiver, amount) —
the same natural key we've used throughout this project.
"""
import os
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise SystemExit("DATABASE_URL not found. Check your .env file.")

engine = create_engine(DATABASE_URL)


def populate_alerts():
    narratives = pd.read_csv("alert_narratives.csv", parse_dates=["txn_timestamp"])
    print(f"Loaded {len(narratives)} narratives to insert as alerts.")

    with engine.connect() as conn:
        # Clear existing alerts first — this script is meant to be
        # re-run whenever Phase 4 output changes (idempotent reload,
        # same pattern as load_to_database.py in Phase 1).
        conn.execute(text("DELETE FROM alerts"))
        conn.commit()

        inserted = 0
        skipped = 0
        for _, row in narratives.iterrows():
            # Find the matching txn_id using the natural key
            result = conn.execute(text("""
                SELECT txn_id FROM transactions
                WHERE txn_timestamp = :ts
                  AND sender_account = :sender
                  AND receiver_account = :receiver
                  AND amount = :amount
                LIMIT 1
            """), {
                "ts": row["txn_timestamp"],
                "sender": row["sender_account"],
                "receiver": row["receiver_account"],
                "amount": float(row["amount"]),
            }).fetchone()

            if result is None:
                skipped += 1
                continue

            txn_id = result[0]
            rule_flags = [f"rule_{i}" for i in range(int(row["rule_flags_count"]))]  # placeholder array

            conn.execute(text("""
                INSERT INTO alerts (txn_id, rule_flags, ml_anomaly_score, final_risk_score, explanation, analyst_status)
                VALUES (:txn_id, :rule_flags, :ml_score, :risk_score, :explanation, 'PENDING')
            """), {
                "txn_id": txn_id,
                "rule_flags": rule_flags,
                "ml_score": float(row["combined_risk_score"]),  # reuse combined score here for simplicity
                "risk_score": float(row["combined_risk_score"]) * 100,  # store as 0-100 for readability
                "explanation": row["explanation"],
            })
            inserted += 1

        conn.commit()

    print(f"Inserted {inserted} alerts into the database.")
    if skipped:
        print(f"Skipped {skipped} alerts — no matching transaction found (check for data drift).")


if __name__ == "__main__":
    populate_alerts()

    with engine.connect() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM alerts")).scalar()
        print(f"\nTotal alerts now in database: {count}")
