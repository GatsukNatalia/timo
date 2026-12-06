from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .config import (ROOT, DB_PATH, REFERENCE_DATA, TARGET, EXCLUDED_COLUMNS,
                     THRESHOLD, REVIEW_CAPACITY, PSI_LIMIT)
from .quality import quality_checks
from .storage import connect, log_run, save_batch, utc_now
from .model_registry import load_active_model
from .monitoring import psi_numeric, psi_categorical, calculate_metrics, monitoring_alerts, retraining_required


def previous_batch_metrics(con, current_batch):
    rows = con.execute("SELECT batch, metric, value FROM metrics_history").fetchall()
    data = {}
    for batch, metric, value in rows:
        data.setdefault(batch, {})[metric] = value
    prior = [b for b in sorted(data) if b < current_batch]
    return data[prior[-1]] if prior else None


def process_batch(file_path: str | Path, db_path: str | Path = DB_PATH, root: Path = ROOT) -> dict:
    started_clock = time.perf_counter()
    started_at = utc_now()
    path = Path(file_path)
    batch = path.stem
    raw = pd.read_csv(path)
    check = quality_checks(raw, require_label=False)
    model, model_info = load_active_model(root / "models")
    version = model_info["version"]
    con = connect(db_path)

    if not check["ok"]:
        duration = time.perf_counter() - started_clock
        failed_checks = check["table"].loc[(check["table"]["Нарушений"] > 0) & check["table"]["Блокирующая"], "Проверка"].tolist()
        message = "; ".join(check["warnings"] + failed_checks)
        log_run(con, batch, started_at, "REJECTED", len(raw), version, duration, message)
        con.close()
        return {"batch": batch, "status": "REJECTED", "rows": len(raw), "message": message}

    y = raw[TARGET].astype(int) if TARGET in raw.columns else None
    X = raw.drop(columns=[c for c in EXCLUDED_COLUMNS if c in raw.columns])
    probability = model.predict_proba(X)[:, 1]
    n = len(raw)
    k = max(1, int(np.ceil(n * REVIEW_CAPACITY))) if n else 0
    order = np.argsort(-probability, kind="stable")
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(1, n + 1)
    review = ranks <= k
    pred = pd.DataFrame({
        "PolicyNumber": raw["PolicyNumber"].astype(str).values,
        "probability": probability,
        "risk_rank": ranks,
        "review_priority": review.astype(int),
        "threshold_flag": (probability >= THRESHOLD).astype(int),
    })

    metrics = {
        "applications": float(n),
        "quality_error_rate": float(check["error_rate"]),
        "quality_affected_rows": float(check["affected_rows"]),
        "mean_predicted_risk": float(np.mean(probability)),
        "expected_fraud_count": float(np.sum(probability)),
        "threshold_risk_share": float(np.mean(probability >= THRESHOLD)),
        "review_queue_share": float(np.mean(review)),
        "review_queue_count": float(k),
    }
    if REFERENCE_DATA.exists():
        ref = pd.read_csv(REFERENCE_DATA)
        for col in ["Age", "Deductible"]:
            metrics[f"psi_{col.lower()}"] = psi_numeric(ref[col], raw[col])
        for col in ["Fault", "BasePolicy"]:
            metrics[f"psi_{col.lower()}"] = psi_categorical(ref[col], raw[col])
    if y is not None and y.nunique() > 1:
        metrics.update(calculate_metrics(y, probability, THRESHOLD, REVIEW_CAPACITY))
        metrics["prevalence_gap"] = abs(metrics["mean_predicted_risk"] - metrics["actual_fraud_rate"])
    else:
        metrics["prevalence_gap"] = None

    previous = previous_batch_metrics(con, batch)
    alerts = monitoring_alerts(metrics, previous)
    should_retrain, retrain_reasons = retraining_required(metrics)
    metrics["alert_count"] = float(len(alerts))
    metrics["retraining_signal"] = float(should_retrain)
    duration = time.perf_counter() - started_clock
    metrics["duration_seconds"] = float(duration)

    save_batch(con, batch, raw, pred, metrics, version)
    message = " | ".join(alerts + (["Переобучение: " + "; ".join(retrain_reasons)] if should_retrain else []))
    log_run(con, batch, started_at, "OK", n, version, duration, message)
    con.close()
    return {"batch": batch, "status": "OK", "rows": n, "model_version": version,
            "metrics": metrics, "alerts": alerts, "retraining_required": should_retrain,
            "retraining_reasons": retrain_reasons, "duration_seconds": duration}


def main():
    parser = argparse.ArgumentParser(description="Обработка одной порции страховых заявлений")
    parser.add_argument("--file", required=True, help="Путь к CSV-порции")
    parser.add_argument("--db", default=str(DB_PATH))
    args = parser.parse_args()
    result = process_batch(args.file, args.db)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
