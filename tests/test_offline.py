"""Офлайн-проверки без Triton: предобработка, схема данных, манифесты.

Запуск: pytest -v tests/test_offline.py
"""
from __future__ import annotations

import hashlib
import json

import pytest

from simsearch import config
from simsearch.encoder import dedup_key, preprocess


def _load_eval_queries() -> list[dict]:
    with open(config.EVAL_QUERIES_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _load_self_test() -> list[dict]:
    return json.loads(config.SELF_TEST_PATH.read_text(encoding="utf-8"))["items"]


def test_preprocess_nfc_and_whitespace():
    assert preprocess("  a\u00a0\n b  ") == "a b"
    # NFC: latin a + combining acute → precomposed
    assert preprocess("a\u0301") == "á"


def test_dedup_key_collapses_case_and_punct():
    assert dedup_key("How-To: C#?") == dedup_key("how to c#")
    assert dedup_key("Hello") != dedup_key("Hallo")


def test_eval_queries_schema_and_reasons():
    queries = _load_eval_queries()
    assert len(queries) >= 10
    assert len(queries) == config.N_EVAL_PAIRS
    overrides = json.loads((config.DATA_DIR / "eval_reason_overrides.json").read_text(encoding="utf-8"))
    for q in queries:
        assert isinstance(q["query"], str) and q["query"]
        assert q["expected_ids"] and all(isinstance(x, int) for x in q["expected_ids"])
        assert len(q["expected_texts"]) == len(q["expected_ids"])
        assert isinstance(q["reason"], str) and len(q["reason"]) > 20
        # шаблонная фраза «Пара помечена…» больше не должна оставаться
        assert not q["reason"].startswith("Пара помечена")
    for key in list(overrides)[:10]:
        assert any(q["query"] == key for q in queries), f"override без запроса: {key!r}"


def test_self_test_schema():
    items = _load_self_test()
    assert len(items) >= 10
    ids = [x["id"] for x in items]
    assert len(set(ids)) == len(ids)
    for x in items:
        assert "text" in x and "id" in x


def test_selection_and_manifest_present():
    sel = json.loads(config.SELECTION_PATH.read_text(encoding="utf-8"))
    man = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert sel["catalog_size"] == config.CATALOG_SIZE
    assert sel["dataset_revision"] == config.DATASET_REVISION
    assert "catalog_sha256" in sel
    assert man["n_vectors"] == config.CATALOG_SIZE
    assert man["dim"] == config.EMBEDDING_DIM
    assert man["model_revision"] == config.MODEL_REVISION
    assert man["n_unique_ids"] == config.CATALOG_SIZE
    assert len(man["index_sha256"]) == 64
    assert len(man["catalog_sha256"]) == 64


def test_expected_checksums_reference():
    """Эталон хранится отдельно от файлов, которые перезаписывает сборка.

    На закоммиченном состоянии описания сборки (manifest/selection) должны с ним совпадать;
    если сборка изменила их, а эталон нет — это видно в git diff и в verify_artifacts.py.
    """
    exp = json.loads(config.EXPECTED_CHECKSUMS_PATH.read_text(encoding="utf-8"))
    for key in ("catalog_file_sha256", "catalog_content_sha256", "index_sha256"):
        assert len(exp[key]) == 64, key
    assert exp["n_vectors"] == config.CATALOG_SIZE
    assert exp["dim"] == config.EMBEDDING_DIM
    assert config.EXPECTED_CHECKSUMS_PATH not in (config.MANIFEST_PATH, config.SELECTION_PATH)


@pytest.mark.skipif(not config.CATALOG_PATH.exists(), reason="catalog.parquet ещё не собран")
def test_catalog_matches_expected_content_digest():
    import pandas as pd

    cat = pd.read_parquet(config.CATALOG_PATH)
    assert len(cat) == config.CATALOG_SIZE
    payload = "\n".join(f"{int(i)}\t{t}" for i, t in zip(cat["id"], cat["text"]))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    exp = json.loads(config.EXPECTED_CHECKSUMS_PATH.read_text(encoding="utf-8"))
    assert digest == exp["catalog_content_sha256"]


@pytest.mark.skipif(not config.INDEX_PATH.exists(), reason="faiss.index ещё не собран")
def test_index_ntotal_and_ids_match_catalog():
    import faiss
    import numpy as np
    import pandas as pd

    index = faiss.read_index(str(config.INDEX_PATH))
    cat = pd.read_parquet(config.CATALOG_PATH)
    assert index.ntotal == config.CATALOG_SIZE
    assert index.d == config.EMBEDDING_DIM
    ids = faiss.vector_to_array(index.id_map)
    assert set(ids.tolist()) == set(cat["id"].tolist())
