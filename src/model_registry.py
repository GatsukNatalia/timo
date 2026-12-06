from __future__ import annotations
import json
from pathlib import Path
import sys
import joblib
from .config import MODELS_DIR, CURRENT_MODEL


def read_current(path: Path = CURRENT_MODEL) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_current(info: dict, path: Path = CURRENT_MODEL):
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")


def load_active_model(models_dir: Path = MODELS_DIR):
    info = read_current(models_dir / "current.json")
    project_root = models_dir.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    model = joblib.load(models_dir / info["model_file"])
    return model, info


def promote_model(version: str, model_file: str, previous: str, models_dir: Path = MODELS_DIR):
    info = {"version": version, "model_file": model_file, "previous": previous,
            "status": "active", "threshold_from_pr4": 0.06, "review_capacity": 0.10}
    write_current(info, models_dir / "current.json")


def rollback_model(models_dir: Path = MODELS_DIR):
    current = read_current(models_dir / "current.json")
    previous = current.get("previous")
    if not previous:
        raise ValueError("Для текущей версии не задана предыдущая версия")
    previous_file = f"model_{previous}.joblib"
    if not (models_dir / previous_file).exists():
        raise FileNotFoundError(previous_file)
    write_current({"version": previous, "model_file": previous_file,
                   "previous": None, "status": "active",
                   "threshold_from_pr4": 0.06, "review_capacity": 0.10},
                  models_dir / "current.json")
    return previous
