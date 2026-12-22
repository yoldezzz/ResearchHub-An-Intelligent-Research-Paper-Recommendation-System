from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

SEED = 42
VAL_FRACTION = 0.10
TEST_FRACTION = 0.20
MIN_TAG_PAPERS = 5
