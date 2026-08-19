"""
Phase 1, Day 2 — Step A: Account Generator
Creates a population of realistic Indian bank accounts.
These accounts are the "actors" that will transact with each other
in generate_transactions.py.
"""
import random
from datetime import datetime, timedelta
from faker import Faker
import pandas as pd

fake = Faker("en_IN")  # Indian locale — realistic Indian names, cities
Faker.seed(42)
random.seed(42)

NUM_ACCOUNTS = 500  # population size — enough for realistic network patterns

BANKS = ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Punjab National Bank",
         "Bank of Baroda", "Kotak Mahindra Bank", "Canara Bank"]

ACCOUNT_TYPES = ["savings", "current", "business"]
# Real-world distribution: most retail accounts are savings
ACCOUNT_TYPE_WEIGHTS = [0.70, 0.20, 0.10]

# KYC risk tiering — most customers are low risk; this matters later
# because our rule engine and ML model should weight high-risk accounts
# more heavily when scoring suspicious activity.
RISK_WEIGHTS = [0.80, 0.15, 0.05]  # LOW, MEDIUM, HIGH


def generate_accounts(n=NUM_ACCOUNTS):
    accounts = []
    for i in range(n):
        account_id = f"ACC{100000 + i}"
        holder_name = fake.name()
        account_type = random.choices(ACCOUNT_TYPES, weights=ACCOUNT_TYPE_WEIGHTS)[0]
        bank = random.choice(BANKS)
        city = fake.city()
        # Accounts opened over the last 8 years — gives us a realistic mix
        # of long-standing and newer accounts (newer accounts are often
        # weighted higher risk in real AML systems).
        days_ago = random.randint(30, 8 * 365)
        opened_date = (datetime.now() - timedelta(days=days_ago)).date()
        risk_category = random.choices(["LOW", "MEDIUM", "HIGH"], weights=RISK_WEIGHTS)[0]

        accounts.append({
            "account_id": account_id,
            "account_holder": holder_name,
            "account_type": account_type,
            "bank_name": bank,
            "city": city,
            "account_opened": opened_date,
            "risk_category": risk_category,
        })
    return pd.DataFrame(accounts)


if __name__ == "__main__":
    df = generate_accounts()
    df.to_csv("accounts.csv", index=False)
    print(f"Generated {len(df)} accounts -> accounts.csv")
    print(df.head(10))
    print("\nRisk category distribution:")
    print(df["risk_category"].value_counts())
    print("\nAccount type distribution:")
    print(df["account_type"].value_counts())
