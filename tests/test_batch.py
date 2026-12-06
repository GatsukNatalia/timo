import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.quality import quality_checks
from src.storage import table_counts
from src.config import ROOT, DB_PATH


def test_quality_accepts_real_batch():
    df = pd.read_csv(ROOT / "data/incoming/batch_01.csv")
    assert quality_checks(df)["ok"] is True


def test_quality_rejects_corrupted_batch():
    df = pd.read_csv(ROOT / "data/incoming/batch_01.csv").head(30).copy()
    df.loc[df.index[0], "Fault"] = "Unknown"
    assert quality_checks(df)["ok"] is False
