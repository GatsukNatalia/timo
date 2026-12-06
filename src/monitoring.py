from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score
from .config import PSI_LIMIT, ROC_AUC_LIMIT, PREVALENCE_GAP_LIMIT, MISSING_RATE_LIMIT, DOMAIN_CHANGE_LIMIT, BATCH_TIME_LIMIT_SECONDS


def psi_numeric(reference, current, bins=10):
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return psi_categorical(ref, cur)
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, bins=edges)[0].astype(float) + 1e-5
    b = np.histogram(cur, bins=edges)[0].astype(float) + 1e-5
    a /= a.sum(); b /= b.sum()
    return float(np.sum((b - a) * np.log(b / a)))


def psi_categorical(reference, current):
    a = pd.Series(reference).fillna("__MISSING__").astype(str)
    b = pd.Series(current).fillna("__MISSING__").astype(str)
    cats = sorted(set(a.unique()) | set(b.unique()))
    pa = a.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + 1e-5
    pb = b.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + 1e-5
    pa /= pa.sum(); pb /= pb.sum()
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def calculate_metrics(y_true, probability, threshold, top_fraction=0.10):
    y = np.asarray(y_true).astype(int)
    p = np.asarray(probability, dtype=float)
    pred = p >= threshold
    n = len(y)
    k = max(1, int(np.ceil(n * top_fraction))) if n else 0
    top_idx = np.argsort(-p, kind="stable")[:k]
    top_y = y[top_idx]
    prevalence = float(y.mean()) if n else float("nan")
    precision_k = float(top_y.mean()) if k else float("nan")
    recall_k = float(top_y.sum() / y.sum()) if y.sum() else float("nan")
    lift_k = float(precision_k / prevalence) if prevalence > 0 else float("nan")
    out = {
        "actual_fraud_count": float(y.sum()),
        "actual_fraud_rate": prevalence,
        "average_precision": float(average_precision_score(y, p)) if y.sum() else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "precision_threshold": float(precision_score(y, pred, zero_division=0)),
        "recall_threshold": float(recall_score(y, pred, zero_division=0)),
        "f1_threshold": float(f1_score(y, pred, zero_division=0)),
        "precision_at_10pct": precision_k,
        "recall_at_10pct": recall_k,
        "lift_at_10pct": lift_k,
    }
    return out


def monitoring_alerts(metrics: dict, previous: dict | None = None) -> list[str]:
    alerts = []
    for key, value in metrics.items():
        if key.startswith("psi_") and value is not None and np.isfinite(value) and value > PSI_LIMIT:
            alerts.append(f"PSI {key} = {value:.3f} выше {PSI_LIMIT:.2f}: проверить дрейф данных")
    if metrics.get("quality_error_rate", 0) > MISSING_RATE_LIMIT:
        alerts.append("Доля строк с замечаниями качества выше 5%: проверить источник данных")
    if metrics.get("roc_auc") is not None and np.isfinite(metrics.get("roc_auc", np.nan)) and metrics["roc_auc"] < ROC_AUC_LIMIT:
        alerts.append(f"ROC-AUC = {metrics['roc_auc']:.3f} ниже {ROC_AUC_LIMIT:.2f}: рассмотреть переобучение")
    if metrics.get("prevalence_gap") is not None and np.isfinite(metrics.get("prevalence_gap", np.nan)) and metrics["prevalence_gap"] > PREVALENCE_GAP_LIMIT:
        alerts.append("Разница между средней прогнозной вероятностью и фактической долей мошенничества выше 5 п. п.")
    if previous and previous.get("mean_predicted_risk") is not None:
        delta = abs(metrics.get("mean_predicted_risk", 0) - previous.get("mean_predicted_risk", 0))
        if delta > DOMAIN_CHANGE_LIMIT:
            alerts.append(f"Средний прогнозируемый риск изменился на {delta:.1%} относительно предыдущей порции")
    if metrics.get("duration_seconds", 0) > BATCH_TIME_LIMIT_SECONDS:
        alerts.append("Время обработки порции превысило 60 секунд")
    return alerts


def retraining_required(metrics: dict) -> tuple[bool, list[str]]:
    reasons = []
    if any(k.startswith("psi_") and v is not None and np.isfinite(v) and v > PSI_LIMIT for k, v in metrics.items()):
        reasons.append("PSI ключевого признака превысил 0,25")
    if metrics.get("roc_auc") is not None and np.isfinite(metrics.get("roc_auc", np.nan)) and metrics["roc_auc"] < ROC_AUC_LIMIT:
        reasons.append("ROC-AUC на размеченной порции ниже 0,80")
    if metrics.get("prevalence_gap") is not None and np.isfinite(metrics.get("prevalence_gap", np.nan)) and metrics["prevalence_gap"] > PREVALENCE_GAP_LIMIT:
        reasons.append("Расхождение прогнозной и фактической доли класса выше 5 п. п.")
    return bool(reasons), reasons
