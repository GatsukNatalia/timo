"""Изолированная демонстрация переключения указателя версии и отката.
Кандидат из retrain.py не принимается автоматически: этот скрипт проверяет
только технический механизм version pointer в отдельной копии каталога.
"""
from pathlib import Path
import shutil
import json
import tempfile
from src.config import ROOT
from src.model_registry import promote_model, rollback_model, read_current, load_active_model

source = ROOT / "models"
with tempfile.TemporaryDirectory() as tmp:
    demo = Path(tmp) / "models"
    shutil.copytree(source, demo, ignore=shutil.ignore_patterns("current.json"))
    (demo / "current.json").write_text(json.dumps({
        "version": "v1", "model_file": "model_v1.joblib", "previous": None,
        "status": "active", "threshold_from_pr4": 0.06, "review_capacity": 0.10
    }, indent=2), encoding="utf-8")
    before = read_current(demo / "current.json")
    promote_model("v2_candidate", "model_v2_candidate.joblib", "v1", demo)
    after_switch = read_current(demo / "current.json")
    loaded_candidate, loaded_info = load_active_model(demo)
    candidate_loaded = loaded_info["version"] == "v2_candidate"
    restored = rollback_model(demo)
    after_rollback = read_current(demo / "current.json")
    result = {
        "before": before["version"],
        "temporary_switch": after_switch["version"],
        "candidate_loaded_in_isolated_copy": candidate_loaded,
        "rollback_result": restored,
        "after_rollback": after_rollback["version"],
        "production_pointer_changed": False,
        "note": "Проверка выполнена в изолированной копии; действующий models/current.json не изменялся."
    }
    out = ROOT / "results/tables/rollback_demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
