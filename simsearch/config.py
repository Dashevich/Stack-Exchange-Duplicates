"""Единое место для всех версий и путей, от которых зависит воспроизводимость."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# --- Данные ---------------------------------------------------------------
DATASET_REPO = "sentence-transformers/stackexchange-duplicates"
DATASET_REVISION = "1c9657aec12d9e101667bb9593efcc623c4a68ff"  # коммит датасета на HF Hub
DATASET_FILE = "title-title-pair/train-00000-of-00001.parquet"

CATALOG_SIZE = 100_000
N_EVAL_PAIRS = 500  # сколько пар-дубликатов отложить под запросы (вторая проверка)

# --- Модель ---------------------------------------------------------------
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_DIM = 384
TOP_K = 5

# --- Артефакты ------------------------------------------------------------
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
CATALOG_PATH = ARTIFACTS_DIR / "catalog.parquet"  # таблица id -> текст
INDEX_PATH = ARTIFACTS_DIR / "faiss.index"
MANIFEST_PATH = ARTIFACTS_DIR / "faiss.manifest.json"
EVAL_QUERIES_PATH = DATA_DIR / "eval_queries.jsonl"
SELF_TEST_PATH = DATA_DIR / "self_test_ids.json"

TRITON_MODEL_NAME = "neighbors"
TRITON_URL_DEFAULT = "localhost:8000"
