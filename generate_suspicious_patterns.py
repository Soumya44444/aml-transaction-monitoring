"""
Phase 1, Day 3 — Suspicious Pattern Injector
Takes the clean transaction population (normal_transactions.csv) and
INJECTS four AML typologies on top of it. Each injected transaction
is labeled is_suspicious=True with a pattern_type — this is your
ground truth for backtesting in later phases.

Design principle: injected transactions should look like they belong
in the dataset (similar timestamp range, similar account pool) but
carry the distinguishing statistical signature of a real typology.
That's what your rule engine (Day-later, Phase 2) and ML model
(Phase 3) will learn to catch.
"""
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

random.seed(7)
np.random.seed(7)

CTR_THRESHOLD = 1000000  # ₹10 Lakh — PMLA/FIU-IND cash transaction reporting threshold


def inject_structuring(accounts_df, base_date, num_cases=25):
    """
    One account makes 3-5 deposits, each just under the ₹10L threshold,
    within a short window (1-3 days) — clearly trying to dodge CTR filing.
    Real pattern: amounts cluster tightly between 850k-980k, not randomly
    below 10L, because launderers keep amounts as high as possible while
    staying under the line.
    """
    rows = []
    account_ids = accounts_df["account_id"].tolist()
    for _ in range(num_cases):
        sender = random.choice(account_ids)
        receiver = random.choice([a for a in account_ids if a != sender])
        num_deposits = random.randint(3, 5)
        window_days = random.randint(1, 3)
        start = base_date + timedelta(days=random.randint(0, 170))

        for _ in range(num_deposits):
            amount = round(np.random.uniform(850000, 980000), 2)  # just under 10L, tightly clustered
            ts = start + timedelta(
                days=random.randint(0, window_days),
                hours=random.randint(8, 20),
                minutes=random.randint(0, 59)
            )
            rows.append({
                "txn_timestamp": ts,
                "sender_account": sender,
                "receiver_account": receiver,
                "amount": amount,
                "txn_type": "deposit",
                "channel": random.choice(["branch", "mobile"]),
                "is_suspicious": True,
                "pattern_type": "structuring",
            })
    return rows


def inject_layering(accounts_df, base_date, num_cases=20):
    """
    Money moves A -> B -> C -> D (3-4 hops) within hours, each hop
    keeping ~90-98% of the amount (small deductions mimic fees, making
    it look organic). Real launderers move fast to outrun manual review.
    """
    rows = []
    account_ids = accounts_df["account_id"].tolist()
    for _ in range(num_cases):
        chain = random.sample(account_ids, random.randint(4, 5))
        amount = round(np.random.uniform(300000, 900000), 2)
        start = base_date + timedelta(days=random.randint(0, 170), hours=random.randint(0, 23))

        current_amount = amount
        current_time = start
        for i in range(len(chain) - 1):
            current_time += timedelta(minutes=random.randint(15, 90))  # fast hops
            current_amount *= np.random.uniform(0.90, 0.98)  # slight shrinkage each hop
            rows.append({
                "txn_timestamp": current_time,
                "sender_account": chain[i],
                "receiver_account": chain[i + 1],
                "amount": round(current_amount, 2),
                "txn_type": random.choice(["neft", "imps", "rtgs"]),
                "channel": "netbanking",
                "is_suspicious": True,
                "pattern_type": "layering",
            })
    return rows


def inject_round_tripping(accounts_df, base_date, num_cases=15):
    """
    Money leaves account A, passes through 1-2 intermediaries, and
    returns to A within a short window (hours to 2 days). Used to
    fake transaction volume/legitimacy without real economic purpose.
    """
    rows = []
    account_ids = accounts_df["account_id"].tolist()
    for _ in range(num_cases):
        origin = random.choice(account_ids)
        intermediaries = random.sample(
            [a for a in account_ids if a != origin], random.randint(1, 2)
        )
        chain = [origin] + intermediaries + [origin]
        amount = round(np.random.uniform(200000, 700000), 2)
        start = base_date + timedelta(days=random.randint(0, 170), hours=random.randint(0, 20))

        current_time = start
        current_amount = amount
        for i in range(len(chain) - 1):
            current_time += timedelta(hours=random.randint(2, 48))
            current_amount *= np.random.uniform(0.95, 0.99)
            rows.append({
                "txn_timestamp": current_time,
                "sender_account": chain[i],
                "receiver_account": chain[i + 1],
                "amount": round(current_amount, 2),
                "txn_type": random.choice(["neft", "imps"]),
                "channel": "netbanking",
                "is_suspicious": True,
                "pattern_type": "round_tripping",
            })
    return rows


def inject_smurfing(accounts_df, base_date, num_cases=20):
    """
    One source account sends money to many (6-10) different recipients
    within a short window, each transfer individually unremarkable in
    size — but the fan-out pattern itself is the red flag.
    """
    rows = []
    account_ids = accounts_df["account_id"].tolist()
    for _ in range(num_cases):
        source = random.choice(account_ids)
        recipients = random.sample(
            [a for a in account_ids if a != source], random.randint(6, 10)
        )
        start = base_date + timedelta(days=random.randint(0, 170), hours=random.randint(8, 18))

        for recipient in recipients:
            ts = start + timedelta(minutes=random.randint(0, 240))
            amount = round(np.random.uniform(15000, 45000), 2)  # small, unremarkable individually
            rows.append({
                "txn_timestamp": ts,
                "sender_account": source,
                "receiver_account": recipient,
                "amount": amount,
                "txn_type": "upi",
                "channel": "mobile",
                "is_suspicious": True,
                "pattern_type": "smurfing",
            })
    return rows


def generate_suspicious_transactions(accounts_df, base_date):
    all_rows = []
    all_rows += inject_structuring(accounts_df, base_date)
    all_rows += inject_layering(accounts_df, base_date)
    all_rows += inject_round_tripping(accounts_df, base_date)
    all_rows += inject_smurfing(accounts_df, base_date)
    return pd.DataFrame(all_rows)


if __name__ == "__main__":
    accounts_df = pd.read_csv("accounts.csv")
    normal_df = pd.read_csv("normal_transactions.csv", parse_dates=["txn_timestamp"])

    base_date = normal_df["txn_timestamp"].min().normalize()
    suspicious_df = generate_suspicious_transactions(accounts_df, base_date)

    suspicious_df.to_csv("suspicious_transactions.csv", index=False)

    print(f"Generated {len(suspicious_df)} suspicious transactions -> suspicious_transactions.csv")
    print("\nBreakdown by pattern type:")
    print(suspicious_df["pattern_type"].value_counts())
    print(f"\nAs % of total dataset (normal {len(normal_df)} + suspicious {len(suspicious_df)}):")
    total = len(normal_df) + len(suspicious_df)
    print(f"{len(suspicious_df)/total*100:.2f}% suspicious — realistic AML ratios are typically 0.5-3%")
