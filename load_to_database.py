"""
Phase 1, Day 4 — Merge & Load
1. Merges normal_transactions.csv + suspicious_transactions.csv
2. Re-sorts chronologically (so the data reads as one coherent history,
   not two datasets stitched together)
3. Loads accounts first (transactions.sender/receiver reference it via
   foreign key — load order matters, or inserts will fail)
4. Loads transactions
5. Runs sanity checks directly against the DATABASE (not the CSV) —
   this is the real verification step, since it confirms the data
   actually landed correctly, foreign keys held, and types coerced
   properly.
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


def merge_transactions():
    normal_df = pd.read_csv("normal_transactions.csv", parse_dates=["txn_timestamp"])
    suspicious_df = pd.read_csv("suspicious_transactions.csv", parse_dates=["txn_timestamp"])

    merged = pd.concat([normal_df, suspicious_df], ignore_index=True)
    merged = merged.sort_values("txn_timestamp").reset_index(drop=True)

    merged.to_csv("all_transactions.csv", index=False)
    return merged


def clear_existing_data():
    """
    Wipes transactions and accounts before a fresh load. Order matters
    here too — delete transactions FIRST (child table), then accounts
    (parent table), otherwise the foreign key constraint blocks deleting
    an account that's still referenced by a transaction.
    """
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM alerts"))       # depends on transactions
        conn.execute(text("DELETE FROM transactions"))  # depends on accounts
        conn.execute(text("DELETE FROM accounts"))
        conn.commit()
    print("Cleared existing data from alerts, transactions, and accounts tables.")


def load_accounts():
    accounts_df = pd.read_csv("accounts.csv", parse_dates=["account_opened"])
    accounts_df.to_sql("accounts", engine, if_exists="append", index=False, method="multi", chunksize=500)
    print(f"Loaded {len(accounts_df)} accounts into the database.")


def load_transactions(merged_df):
    # Drop columns not in the DB schema's insert path (txn_id is SERIAL, created_at has a DEFAULT)
    cols = ["txn_timestamp", "sender_account", "receiver_account", "amount",
            "txn_type", "channel", "is_suspicious", "pattern_type"]
    merged_df[cols].to_sql("transactions", engine, if_exists="append", index=False, method="multi", chunksize=1000)
    print(f"Loaded {len(merged_df)} transactions into the database.")


def sanity_check():
    with engine.connect() as conn:
        acc_count = conn.execute(text("SELECT COUNT(*) FROM accounts")).scalar()
        txn_count = conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar()
        suspicious_count = conn.execute(
            text("SELECT COUNT(*) FROM transactions WHERE is_suspicious = TRUE")
        ).scalar()
        pattern_breakdown = conn.execute(text("""
            SELECT pattern_type, COUNT(*) FROM transactions
            WHERE is_suspicious = TRUE
            GROUP BY pattern_type
            ORDER BY COUNT(*) DESC
        """)).fetchall()
        orphan_senders = conn.execute(text("""
            SELECT COUNT(*) FROM transactions t
            LEFT JOIN accounts a ON t.sender_account = a.account_id
            WHERE a.account_id IS NULL
        """)).scalar()
        date_range = conn.execute(text("""
            SELECT MIN(txn_timestamp), MAX(txn_timestamp) FROM transactions
        """)).fetchone()

    print("\n=== DATABASE SANITY CHECK ===")
    print(f"Accounts in DB:              {acc_count}")
    print(f"Transactions in DB:          {txn_count}")
    print(f"Suspicious transactions:     {suspicious_count} ({suspicious_count/txn_count*100:.2f}%)")
    print(f"Orphaned sender references:  {orphan_senders}  (should be 0)")
    print(f"Date range:                  {date_range[0]} to {date_range[1]}")
    print("\nPattern breakdown:")
    for pattern, count in pattern_breakdown:
        print(f"  {pattern}: {count}")


if __name__ == "__main__":
    print("Step 1/5: Clearing existing data (fresh reload)...")
    clear_existing_data()

    print("\nStep 2/5: Merging transaction files...")
    merged = merge_transactions()
    print(f"Merged into {len(merged)} total transactions -> all_transactions.csv\n")

    print("Step 3/5: Loading accounts into PostgreSQL...")
    load_accounts()

    print("\nStep 4/5: Loading transactions into PostgreSQL...")
    load_transactions(merged)

    print("\nStep 5/5: Running sanity checks against the live database...")
    sanity_check()
