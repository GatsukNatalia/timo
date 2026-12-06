"""Разделение исходного датасета на initial (60%) и четыре incoming-порции."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MONTH_ORDER = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}


def split_data(source: Path = ROOT / "data/raw/Dataset.csv"):
    df = pd.read_csv(source)
    df = df.assign(_month_order=df["Month"].map(MONTH_ORDER))
    df = df.sort_values(["Year", "_month_order", "WeekOfMonth", "PolicyNumber"], kind="stable")
    df = df.drop(columns="_month_order").reset_index(drop=True)
    n_initial = round(len(df) * 0.6)
    initial = df.iloc[:n_initial].copy()
    remaining = df.iloc[n_initial:]
    (ROOT / "data/initial").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/incoming").mkdir(parents=True, exist_ok=True)
    initial.to_csv(ROOT / "data/initial/initial.csv", index=False)
    for i, part in enumerate(np.array_split(remaining, 4), 1):
        part.to_csv(ROOT / f"data/incoming/batch_{i:02d}.csv", index=False)
    return {"initial": len(initial), "batches": [len(x) for x in np.array_split(remaining, 4)]}


if __name__ == "__main__":
    print(split_data())
