from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from .config import ROOT, TARGET, EXCLUDED_COLUMNS, MODELS_DIR
from .model_registry import load_active_model
from .monitoring import retraining_required
from .storage import connect
from pr4_features import add_features


def build_pipeline(X_fit):
    transformed = add_features(X_fit)
    numeric = transformed.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in transformed.columns if c not in numeric]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ], sparse_threshold=0)
    return Pipeline([
        ("features", FunctionTransformer(add_features, validate=False)),
        ("prep", prep),
        ("model", HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, learning_rate=0.06, l2_regularization=1, random_state=42)),
    ])


def run_retraining(root: Path = ROOT, latest_batch: str = "batch_04") -> dict:
    initial = pd.read_csv(root / "data/initial/initial.csv")
    initial_train = initial.iloc[:int(len(initial) * 0.8)].copy()
    batch_files = sorted((root / "data/incoming").glob("batch_*.csv"))
    batches = {p.stem: pd.read_csv(p) for p in batch_files}
    if latest_batch not in batches:
        raise FileNotFoundError(f"Не найдена порция {latest_batch}")
    latest = batches[latest_batch]
    cut = int(len(latest) * 0.7)
    candidate_train_latest = latest.iloc[:cut].copy()
    validation = latest.iloc[cut:].copy()
    prior_batches = [batches[k] for k in sorted(batches) if k < latest_batch]
    train_parts = [initial_train, *prior_batches, candidate_train_latest]
    expanded_train = pd.concat(train_parts, ignore_index=True)
    X_train = expanded_train.drop(columns=[c for c in EXCLUDED_COLUMNS if c in expanded_train.columns])
    y_train = expanded_train[TARGET].astype(int)
    X_valid = validation.drop(columns=[c for c in EXCLUDED_COLUMNS if c in validation.columns])
    y_valid = validation[TARGET].astype(int)

    active_model, active_info = load_active_model(root / "models")
    active_prob = active_model.predict_proba(X_valid)[:, 1]
    candidate = build_pipeline(X_train).fit(X_train, y_train)
    candidate_prob = candidate.predict_proba(X_valid)[:, 1]

    actual_rate = float(y_valid.mean())
    active_auc = float(roc_auc_score(y_valid, active_prob)) if y_valid.nunique() > 1 else float("nan")
    candidate_auc = float(roc_auc_score(y_valid, candidate_prob)) if y_valid.nunique() > 1 else float("nan")
    active_gap = abs(float(active_prob.mean()) - actual_rate)
    candidate_gap = abs(float(candidate_prob.mean()) - actual_rate)
    active_ap = float(average_precision_score(y_valid, active_prob)) if y_valid.sum() else float("nan")
    candidate_ap = float(average_precision_score(y_valid, candidate_prob)) if y_valid.sum() else float("nan")

    # Predefined replacement rule: ROC-AUC no worse than 0.01 and lower prevalence calibration gap.
    roc_ok = candidate_auc >= active_auc - 0.01
    calibration_ok = candidate_gap < active_gap
    accepted = bool(roc_ok and calibration_ok)
    candidate_path = root / "models" / "model_v2_candidate.joblib"
    joblib.dump(candidate, candidate_path)
    result = {
        "active_version": active_info["version"],
        "candidate_version": "v2_candidate",
        "training_rows": int(len(expanded_train)),
        "validation_rows": int(len(validation)),
        "validation_fraud": int(y_valid.sum()),
        "active": {"roc_auc": active_auc, "average_precision": active_ap, "prevalence_gap": active_gap},
        "candidate": {"roc_auc": candidate_auc, "average_precision": candidate_ap, "prevalence_gap": candidate_gap},
        "rules": {"roc_auc_not_worse_than_0_01": bool(roc_ok), "prevalence_gap_reduced": bool(calibration_ok)},
        "accepted": accepted,
        "decision": "Кандидат принят" if accepted else "Кандидат отклонён; действующая версия сохранена",
        "candidate_file": str(candidate_path.relative_to(root)),
        "note": "Кандидат обучен на initial train + batch_01..batch_03 + первых 70% batch_04; проверка выполнена на последних 30% batch_04."
    }
    (root / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (root / "results" / "tables" / "retraining_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    candidate_meta = {"version": "v2_candidate", "status": "accepted" if accepted else "rejected",
                      "algorithm": "HistGradientBoostingClassifier", "training_rows": int(len(expanded_train)),
                      "validation_rows": int(len(validation)), "validation_fraud": int(y_valid.sum()),
                      "metrics": result["candidate"], "acceptance_rules": result["rules"],
                      "previous_version": active_info["version"]}
    (root / "models" / "model_v2_candidate.json").write_text(json.dumps(candidate_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if accepted:
        # Preserve current version and update pointer only after both gates pass.
        old_file = active_info["model_file"]
        new_file = "model_v2.joblib"
        (root / "models" / new_file).write_bytes(candidate_path.read_bytes())
        current = {"version": "v2", "model_file": new_file, "previous": active_info["version"],
                   "status": "active", "threshold_from_pr4": 0.06, "review_capacity": 0.10}
        (root / "models" / "current.json").write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", default="batch_04")
    args = parser.parse_args()
    print(json.dumps(run_retraining(latest_batch=args.batch), ensure_ascii=False, indent=2))
