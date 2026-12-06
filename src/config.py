from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DATA = DATA_DIR / "raw" / "Dataset.csv"
INITIAL_DATA = DATA_DIR / "initial" / "initial.csv"
INCOMING_DIR = DATA_DIR / "incoming"
REFERENCE_DATA = DATA_DIR / "reference" / "train_reference.csv"
MODELS_DIR = ROOT / "models"
CURRENT_MODEL = MODELS_DIR / "current.json"
DB_PATH = DATA_DIR / "insurance_system.sqlite"
RESULTS_DIR = ROOT / "results"

TARGET = "FraudFound_P"
ID_COLUMNS = ["PolicyNumber", "RepNumber"]
EXCLUDED_COLUMNS = [TARGET, *ID_COLUMNS]
THRESHOLD = 0.06  # экспериментальный порог из ПР4; не является автоматическим решением
REVIEW_CAPACITY = 0.10  # доля заявлений для приоритетной ручной проверки
PSI_LIMIT = 0.25
ROC_AUC_LIMIT = 0.80
PREVALENCE_GAP_LIMIT = 0.05
MISSING_RATE_LIMIT = 0.05
DOMAIN_CHANGE_LIMIT = 0.05
BATCH_TIME_LIMIT_SECONDS = 60.0
API_P95_LIMIT_SECONDS = 1.0
RANDOM_STATE = 42
