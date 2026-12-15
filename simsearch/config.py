"""Единое место для всех версий и путей, от которых зависит воспроизводимость."""
import os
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
MANIFEST_PATH = ARTIFACTS_DIR / "faiss.manifest.json"  # описание последней сборки (пишет build_index.py)
SELECTION_PATH = ARTIFACTS_DIR / "selection.json"  # описание последнего отбора (пишет prepare_data.py)
# Эталонные контрольные суммы: скрипты сборки их не перезаписывают, сверяет verify_artifacts.py
EXPECTED_CHECKSUMS_PATH = ARTIFACTS_DIR / "expected_checksums.json"
EVAL_QUERIES_PATH = DATA_DIR / "eval_queries.jsonl"
SELF_TEST_PATH = DATA_DIR / "self_test_ids.json"
# Опциональный архив готовых артефактов (catalog.parquet + faiss.index).
# Задайте URL через env или сюда после выкладки Release / HF dataset.
ARTIFACTS_ARCHIVE_URL = os.environ.get(
    "SIMSEARCH_ARTIFACTS_URL",
    "",  # пример: "https://github.com/<org>/<repo>/releases/download/v1/artifacts.tar.gz"
)

TRITON_MODEL_NAME = "neighbors"
TRITON_URL_DEFAULT = "localhost:8000"

# Пороги для pytest (минимального Hit@5 в задании нет — это защита от регресса).
HIT_AT_5_FIRST10_MIN = 0.5
HIT_AT_5_SINGLE_MIN = 0.4
