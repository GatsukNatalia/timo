from __future__ import annotations
import json
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_data (
    batch TEXT NOT NULL,
    policy_number TEXT NOT NULL,
    payload TEXT NOT NULL,
    actual_label INTEGER,
    processed_at TEXT NOT NULL,
    PRIMARY KEY (batch, policy_number)
);
CREATE TABLE IF NOT EXISTS predictions (
    batch TEXT NOT NULL,
    policy_number TEXT NOT NULL,
    probability REAL NOT NULL,
    risk_rank INTEGER NOT NULL,
    review_priority INTEGER NOT NULL,
    threshold_flag INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    predicted_at TEXT NOT NULL,
    PRIMARY KEY (batch, policy_number)
);
CREATE TABLE IF NOT EXISTS metrics_history (
    batch TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL,
    recorded_at TEXT NOT NULL,
    PRIMARY KEY (batch, metric)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    batch TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    status TEXT NOT NULL,
    rows INTEGER NOT NULL,
    model_version TEXT,
    duration_seconds REAL,
    message TEXT
);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    con.commit()
    return con


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_batch(con, batch: str, raw: pd.DataFrame, predictions: pd.DataFrame, metrics: dict, model_version: str):
    now = utc_now()
    with con:
        for _, row in raw.iterrows():
            record = row.to_dict()
            label = record.get("FraudFound_P")
            if pd.isna(label):
                label = None
            else:
                label = int(label)
            policy_number = str(record["PolicyNumber"])
            con.execute(
                "INSERT OR REPLACE INTO raw_data(batch, policy_number, payload, actual_label, processed_at) VALUES(?,?,?,?,?)",
                (batch, policy_number, json.dumps(record, ensure_ascii=False, default=str), label, now),
            )
        for _, row in predictions.iterrows():
            con.execute(
                "INSERT OR REPLACE INTO predictions(batch, policy_number, probability, risk_rank, review_priority, threshold_flag, model_version, predicted_at) VALUES(?,?,?,?,?,?,?,?)",
                (batch, str(row["PolicyNumber"]), float(row["probability"]), int(row["risk_rank"]), int(row["review_priority"]), int(row["threshold_flag"]), model_version, now),
            )
        for metric, value in metrics.items():
            if value is None or pd.isna(value):
                value = None
            else:
                value = float(value)
            con.execute(
                "INSERT OR REPLACE INTO metrics_history(batch, metric, value, recorded_at) VALUES(?,?,?,?)",
                (batch, metric, value, now),
            )


def log_run(con, batch, started_at, status, rows, model_version, duration, message=""):
    with con:
        con.execute(
            "INSERT INTO runs(batch, started_at, finished_at, status, rows, model_version, duration_seconds, message) VALUES(?,?,?,?,?,?,?,?)",
            (batch, started_at, utc_now(), status, int(rows), model_version, float(duration), str(message)),
        )


def read_metrics(db_path: str | Path) -> pd.DataFrame:
    with connect(db_path) as con:
        return pd.read_sql_query("SELECT * FROM metrics_history ORDER BY batch, metric", con)


def read_predictions(db_path: str | Path, batch: str | None = None, limit: int = 100) -> pd.DataFrame:
    query = "SELECT * FROM predictions"
    params = []
    if batch:
        query += " WHERE batch = ?"
        params.append(batch)
    query += " ORDER BY probability DESC LIMIT ?"
    params.append(int(limit))
    with connect(db_path) as con:
        return pd.read_sql_query(query, con, params=params)


def table_counts(db_path: str | Path) -> dict:
    with connect(db_path) as con:
        return {table: con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                for table in ["raw_data", "predictions", "metrics_history", "runs"]}
