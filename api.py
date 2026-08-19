"""
Phase 6, Step B — FastAPI Backend

Wraps the alerts/transactions/accounts data as a proper REST API.
This is deliberately kept separate from app.py (the Streamlit
dashboard) — in a real system, the dashboard would be ONE consumer
of this API, not the only way to access the data. Other systems
(a mobile app, another team's tooling, a scheduled batch job) could
hit these same endpoints.

Run with: uvicorn api:app --reload
Interactive docs auto-generated at: http://127.0.0.1:8000/docs
"""
import os
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import pandas as pd

load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise SystemExit("DATABASE_URL not found. Check your .env file.")

engine = create_engine(DATABASE_URL)

app = FastAPI(
    title="AML Transaction Monitoring API",
    description="Alerts, transactions, and account data for the AML detection system",
    version="1.0.0",
)


# --- Response models (Pydantic) — these define the API's contract,
# so consumers know exactly what shape of data to expect back. ---

class AlertSummary(BaseModel):
    alert_id: int
    txn_timestamp: datetime
    sender_account: str
    receiver_account: str
    amount: float
    final_risk_score: float
    analyst_status: str


class AlertDetail(AlertSummary):
    explanation: str
    analyst_notes: Optional[str] = None
    sender_risk_category: str
    sender_account_type: str


class StatusUpdate(BaseModel):
    analyst_status: str  # PENDING, CONFIRMED, FALSE_POSITIVE
    analyst_notes: Optional[str] = None


@app.get("/")
def root():
    return {
        "message": "AML Transaction Monitoring API",
        "docs": "/docs",
        "endpoints": ["/alerts", "/alerts/{alert_id}", "/accounts/{account_id}", "/stats"],
    }


@app.get("/stats")
def get_stats():
    """High-level dashboard numbers — same metrics shown at the top of app.py."""
    with engine.connect() as conn:
        total = conn.execute(text("SELECT COUNT(*) FROM alerts")).scalar()
        pending = conn.execute(text("SELECT COUNT(*) FROM alerts WHERE analyst_status = 'PENDING'")).scalar()
        confirmed = conn.execute(text("SELECT COUNT(*) FROM alerts WHERE analyst_status = 'CONFIRMED'")).scalar()
        false_positive = conn.execute(text("SELECT COUNT(*) FROM alerts WHERE analyst_status = 'FALSE_POSITIVE'")).scalar()

    return {
        "total_alerts": total,
        "pending_review": pending,
        "confirmed": confirmed,
        "false_positives": false_positive,
    }


@app.get("/alerts", response_model=list[AlertSummary])
def list_alerts(
    min_risk_score: float = Query(0, ge=0, le=100, description="Minimum combined risk score (0-100)"),
    status: Optional[str] = Query(None, description="Filter by PENDING, CONFIRMED, or FALSE_POSITIVE"),
    limit: int = Query(50, le=500, description="Max results to return"),
):
    """
    Lists alerts, ranked by risk score, with optional filters.
    Mirrors the sidebar filters in the Streamlit dashboard, but as a
    reusable API endpoint any client can call.
    """
    query = """
        SELECT al.alert_id, t.txn_timestamp, t.sender_account, t.receiver_account,
               t.amount, al.final_risk_score, al.analyst_status
        FROM alerts al
        JOIN transactions t ON al.txn_id = t.txn_id
        WHERE al.final_risk_score >= :min_score
    """
    params = {"min_score": min_risk_score}

    if status:
        query += " AND al.analyst_status = :status"
        params["status"] = status.upper()

    query += " ORDER BY al.final_risk_score DESC LIMIT :limit"
    params["limit"] = limit

    with engine.connect() as conn:
        result = conn.execute(text(query), params).fetchall()

    return [
        AlertSummary(
            alert_id=r[0], txn_timestamp=r[1], sender_account=r[2], receiver_account=r[3],
            amount=float(r[4]), final_risk_score=float(r[5]), analyst_status=r[6]
        ) for r in result
    ]


@app.get("/alerts/{alert_id}", response_model=AlertDetail)
def get_alert(alert_id: int):
    """Full detail for one alert — the API equivalent of the Streamlit detail panel."""
    query = """
        SELECT al.alert_id, t.txn_timestamp, t.sender_account, t.receiver_account,
               t.amount, al.final_risk_score, al.analyst_status, al.explanation,
               al.analyst_notes, a.risk_category, a.account_type
        FROM alerts al
        JOIN transactions t ON al.txn_id = t.txn_id
        JOIN accounts a ON t.sender_account = a.account_id
        WHERE al.alert_id = :alert_id
    """
    with engine.connect() as conn:
        result = conn.execute(text(query), {"alert_id": alert_id}).fetchone()

    if result is None:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")

    return AlertDetail(
        alert_id=result[0], txn_timestamp=result[1], sender_account=result[2],
        receiver_account=result[3], amount=float(result[4]), final_risk_score=float(result[5]),
        analyst_status=result[6], explanation=result[7], analyst_notes=result[8],
        sender_risk_category=result[9], sender_account_type=result[10],
    )


@app.patch("/alerts/{alert_id}")
def update_alert(alert_id: int, update: StatusUpdate):
    """
    Updates an alert's analyst status/notes — the API equivalent of
    clicking 'Save Decision' in the Streamlit dashboard. This is the
    same write path app.py uses; both now go through the same
    underlying data, whichever entry point is used.
    """
    valid_statuses = {"PENDING", "CONFIRMED", "FALSE_POSITIVE"}
    if update.analyst_status.upper() not in valid_statuses:
        raise HTTPException(
            status_code=400,
            detail=f"analyst_status must be one of {valid_statuses}"
        )

    with engine.connect() as conn:
        result = conn.execute(text("""
            UPDATE alerts SET analyst_status = :status, analyst_notes = :notes
            WHERE alert_id = :alert_id
        """), {
            "status": update.analyst_status.upper(),
            "notes": update.analyst_notes,
            "alert_id": alert_id,
        })
        conn.commit()

        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")

    return {"alert_id": alert_id, "updated_status": update.analyst_status.upper()}


@app.get("/accounts/{account_id}")
def get_account(account_id: str):
    """Basic account lookup — useful for a client building an account-level risk view."""
    query = "SELECT * FROM accounts WHERE account_id = :account_id"
    with engine.connect() as conn:
        result = conn.execute(text(query), {"account_id": account_id}).fetchone()

    if result is None:
        raise HTTPException(status_code=404, detail=f"Account {account_id} not found")

    return dict(result._mapping)
