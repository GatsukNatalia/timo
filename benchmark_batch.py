from __future__ import annotations
import time
import pandas as pd
from src.config import ROOT
from src.process_batch import process_batch

base = pd.read_csv(ROOT / "data/incoming/batch_01.csv")
parts = []
for i in range(7):
    part = base.copy()
    part["PolicyNumber"] = part["PolicyNumber"].astype(int) + (i + 1) * 100000
    parts.append(part)
large = pd.concat(parts, ignore_index=True).iloc[:10000].copy()
path = ROOT / "results" / "benchmark_10000.csv"
path.parent.mkdir(parents=True, exist_ok=True)
large.to_csv(path, index=False)
start = time.perf_counter()
result = process_batch(path, db_path=ROOT / "results" / "benchmark.sqlite")
elapsed = time.perf_counter() - start
out = {"records": len(large), "elapsed_seconds": elapsed,
       "target_seconds": 60.0, "target_met": elapsed <= 60.0,
       "note": "Синтетический нагрузочный набор сформирован повторением строк batch_01 с новыми PolicyNumber; используется только для замера скорости, не для оценки качества."}
import json
(ROOT / "results/tables/benchmark_10000.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=2))
