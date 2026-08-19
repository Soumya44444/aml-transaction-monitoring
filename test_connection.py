"""
Quick sanity check: confirms Python can reach the Supabase database
and that the 3 tables from schema.sql exist.
"""
import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise SystemExit("DATABASE_URL not found. Did you create a .env file from .env.example?")

engine = create_engine(DATABASE_URL)

with engine.connect() as conn:
    result = conn.execute(text("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = 'public'
        ORDER BY table_name;
    """))
    tables = [row[0] for row in result]

print("Connected successfully.")
print("Tables found:", tables)

expected = {"accounts", "transactions", "alerts"}
if expected.issubset(set(tables)):
    print("✅ All 3 expected tables are present.")
else:
    print("⚠️  Missing tables:", expected - set(tables))