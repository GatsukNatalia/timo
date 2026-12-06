from __future__ import annotations
import json
import shutil
from pathlib import Path
import pandas as pd
from src.config import ROOT, DB_PATH, REFERENCE_DATA
from src.storage import connect, table_counts
from src.process_batch import process_batch


def main():
    # Reference distribution is built from the exact training part used in PR3/PR4.
    initial = pd.read_csv(ROOT / "data/initial/initial.csv")
    train_reference = initial.iloc[:int(len(initial) * 0.8)].copy()
    REFERENCE_DATA.parent.mkdir(parents=True, exist_ok=True)
    train_reference.to_csv(REFERENCE_DATA, index=False)

    # Demonstrate a deliberately corrupted batch: it must be rejected and not stored.
    source = pd.read_csv(ROOT / "data/incoming/batch_01.csv").head(300).copy().reset_index(drop=True)
    source.loc[0, "Fault"] = "Unknown"
    source.loc[1, "Deductible"] = -10
    source.loc[2, "PolicyNumber"] = source.loc[3, "PolicyNumber"]
    corrupt_path = ROOT / "results/tables/batch_corrupted_demo.csv"
    source.to_csv(corrupt_path, index=False)
    corrupt_result = process_batch(corrupt_path)
    print("CORRUPTED BATCH:")
    print(json.dumps(corrupt_result, ensure_ascii=False, indent=2))

    # Process all four real batches in order.
    results = []
    for i in range(1, 5):
        path = ROOT / "data/incoming" / f"batch_{i:02d}.csv"
        result = process_batch(path)
        results.append(result)
        print(f"\nBATCH {i:02d}:")
        print(json.dumps(result, ensure_ascii=False, indent=2, default=float))

    # Demonstrate idempotency: reprocessing batch_01 must not increase raw/prediction row counts.
    before = table_counts(DB_PATH)
    repeated = process_batch(ROOT / "data/incoming/batch_01.csv")
    after = table_counts(DB_PATH)
    idempotency = {
        "before": before,
        "after": after,
        "raw_data_unchanged": before["raw_data"] == after["raw_data"],
        "predictions_unchanged": before["predictions"] == after["predictions"],
        "repeat_status": repeated["status"],
    }
    (ROOT / "results/tables/idempotency.json").write_text(json.dumps(idempotency, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nIDEMPOTENCY:")
    print(json.dumps(idempotency, ensure_ascii=False, indent=2))

    # Export history and create concise per-batch CSV.
    with connect(DB_PATH) as con:
        hist = pd.read_sql_query("SELECT batch, metric, value FROM metrics_history ORDER BY batch, metric", con)
        runs = pd.read_sql_query("SELECT * FROM runs ORDER BY run_id", con)
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    hist.to_csv(ROOT / "results/tables/metrics_history.csv", index=False)
    runs.to_csv(ROOT / "results/tables/runs_history.csv", index=False)
    wide = hist.pivot(index="batch", columns="metric", values="value").reset_index()
    wide.to_csv(ROOT / "results/tables/batch_summary.csv", index=False)
    print("\nSUMMARY:")
    print(wide.to_string(index=False))
    print("\nCOUNTS:", table_counts(DB_PATH))


if __name__ == "__main__":
    main()
