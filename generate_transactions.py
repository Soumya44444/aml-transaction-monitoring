"""
Phase 1, Day 2 — Step B: Normal Transaction Generator
Generates realistic "clean" transactions between accounts over a
6-month window. No suspicious patterns are injected here — that's
Day 3's job (generate_suspicious_patterns.py), which will take this
clean population and layer structuring/layering/smurfing/round-tripping
on top of it.

Design choices explained inline — read the comments, this is the part
that determines whether your whole project's data looks "real" or not.
"""
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from faker import Faker

fake = Faker("en_IN")
Faker.seed(42)
random.seed(42)
np.random.seed(42)

TXN_TYPES = ["upi", "neft", "imps", "rtgs", "deposit", "withdrawal"]
# UPI dominates real Indian retail transaction volume by far
TXN_TYPE_WEIGHTS = [0.55, 0.15, 0.15, 0.03, 0.07, 0.05]

CHANNELS = ["mobile", "netbanking", "branch", "atm"]
CHANNEL_WEIGHTS = [0.65, 0.20, 0.10, 0.05]

SIMULATION_DAYS = 180  # 6-month window
NUM_TRANSACTIONS = 15000  # gives ~30 txns/account average, realistic density


def realistic_amount():
    """
    Real transaction amounts are NOT uniformly random — they cluster
    around common values (salary-like round numbers, small daily
    UPI payments, occasional large transfers). We model this with a
    mixture distribution instead of a single random range, because a
    flat uniform distribution is the #1 tell that a dataset is
    synthetic/naive — and it would also make your suspicious-pattern
    injection (structuring near thresholds) statistically obvious
    rather than realistically hidden in the noise.
    """
    bucket = np.random.choice(
        ["micro", "small", "medium", "large"],
        p=[0.45, 0.35, 0.15, 0.05]
    )
    if bucket == "micro":       # daily UPI spends: chai, groceries, bills
        return round(np.random.uniform(50, 2000), 2)
    elif bucket == "small":     # routine transfers, shopping
        return round(np.random.uniform(2000, 25000), 2)
    elif bucket == "medium":    # rent, salary-adjacent, bigger purchases
        return round(np.random.uniform(25000, 200000), 2)
    else:                       # large transfers, property, business
        return round(np.random.uniform(200000, 950000), 2)  # capped below 10L CTR threshold intentionally for "normal" txns


def random_timestamp(start_date, days_range):
    """
    Transactions aren't evenly spread across 24 hours — they cluster
    during waking hours, with a lull late night. We weight hours
    accordingly instead of picking a uniform random hour.
    """
    day_offset = random.randint(0, days_range - 1)
    date = start_date + timedelta(days=day_offset)

    hour_weights = [0.1]*6 + [1.5]*3 + [2.5]*7 + [1.5]*4 + [0.8]*4  # 24 values
    hour = random.choices(range(24), weights=hour_weights)[0]
    minute = random.randint(0, 59)
    second = random.randint(0, 59)
    return datetime.combine(date, datetime.min.time()) + timedelta(
        hours=hour, minutes=minute, seconds=second
    )


def generate_large_legitimate_transactions(accounts_df, start_date, days, n=12):
    """
    A small number of GENUINE large transactions (>10L) — property
    settlements, business-to-business payments, large one-off transfers.
    These are legitimate and should NOT be flagged as suspicious, even
    though they cross the CTR reporting threshold. Real banks report
    these via CTR filing, but reporting =/= suspicious — that
    distinction is exactly what the CTR rule needs to get right:
    catch every transaction that must be reported, without implying
    each one is inherently criminal.
    """
    account_ids = accounts_df["account_id"].tolist()
    # Bias toward current/business accounts for realism (property deals,
    # supplier payments are more plausible from these account types)
    business_like = accounts_df[accounts_df["account_type"].isin(["current", "business"])]["account_id"].tolist()
    pool = business_like if len(business_like) >= 2 else account_ids

    rows = []
    for _ in range(n):
        sender, receiver = random.sample(pool, 2)
        amount = round(np.random.uniform(1_000_000, 4_500_000), 2)  # 10L - 45L, genuinely large
        timestamp = random_timestamp(start_date, days)
        rows.append({
            "txn_timestamp": timestamp,
            "sender_account": sender,
            "receiver_account": receiver,
            "amount": amount,
            "txn_type": random.choice(["neft", "rtgs"]),  # RTGS is realistic for large transfers
            "channel": "netbanking",
            "is_suspicious": False,
            "pattern_type": None,
        })
    return rows


def generate_transactions(accounts_df, n=NUM_TRANSACTIONS, days=SIMULATION_DAYS):
    account_ids = accounts_df["account_id"].tolist()
    start_date = (datetime.now() - timedelta(days=days)).date()

    transactions = []
    for i in range(n):
        sender, receiver = random.sample(account_ids, 2)  # no self-transfers
        txn_type = random.choices(TXN_TYPES, weights=TXN_TYPE_WEIGHTS)[0]
        channel = random.choices(CHANNELS, weights=CHANNEL_WEIGHTS)[0]
        amount = realistic_amount()
        timestamp = random_timestamp(start_date, days)

        transactions.append({
            "txn_timestamp": timestamp,
            "sender_account": sender,
            "receiver_account": receiver,
            "amount": amount,
            "txn_type": txn_type,
            "channel": channel,
            "is_suspicious": False,
            "pattern_type": None,
        })

    # Add the small batch of genuine large transactions
    transactions += generate_large_legitimate_transactions(accounts_df, start_date, days)

    df = pd.DataFrame(transactions)
    df = df.sort_values("txn_timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    accounts_df = pd.read_csv("accounts.csv")
    txns_df = generate_transactions(accounts_df)
    txns_df.to_csv("normal_transactions.csv", index=False)

    print(f"Generated {len(txns_df)} normal transactions -> normal_transactions.csv")
    print(txns_df.head(10))
    print("\nAmount distribution summary:")
    print(txns_df["amount"].describe())
    print("\nTransaction type distribution:")
    print(txns_df["txn_type"].value_counts())
