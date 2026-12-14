"""Проверки поиска против ЗАПУЩЕННОГО Triton (адрес: переменная TRITON_URL, по умолчанию localhost:8000).

    docker compose up -d
    pytest -v
"""
from __future__ import annotations

import json
import os

import faiss
import numpy as np
import pytest
from tritonclient.utils import InferenceServerException

from simsearch import config
from simsearch.client import NeighborsClient, load_catalog
from simsearch.encoder import encode_one
from simsearch.evaluate import hit_at_5, load_eval_queries, load_self_test, run_queries

SELF_TEST = load_self_test()


@pytest.fixture(scope="session")
def client() -> NeighborsClient:
    c = NeighborsClient(os.environ.get("TRITON_URL", config.TRITON_URL_DEFAULT))
    assert c.is_ready(), "Triton не запущен или модель neighbors не готова (docker compose up -d)"
    return c


@pytest.fixture(scope="session")
def catalog_ids() -> set[int]:
    return set(load_catalog().index.tolist())


# --- Индекс ------------------------------------------------------------------

def test_index_file_has_full_catalog(catalog_ids):
    index = faiss.read_index(str(config.INDEX_PATH))
    ids = faiss.vector_to_array(index.id_map)
    assert index.ntotal == config.CATALOG_SIZE
    assert index.d == config.EMBEDDING_DIM
    assert len(np.unique(ids)) == config.CATALOG_SIZE
    assert set(ids.tolist()) == catalog_ids  # каждый ID открывается в catalog.parquet


# --- Контракт сервиса --------------------------------------------------------

def test_response_contract(client, catalog_ids):
    vec = encode_one("How do I undo the last git commit?")
    ids = client.search_vector(vec)
    assert ids.dtype == np.int64 and ids.shape == (5,)
    assert len(set(ids.tolist())) == 5
    assert set(ids.tolist()) <= catalog_ids


def test_wrong_dimension_rejected_then_next_request_ok(client):
    good = encode_one(SELF_TEST[0]["text"])
    for bad in (np.zeros(config.EMBEDDING_DIM - 1, np.float32),
                np.zeros(config.EMBEDDING_DIM + 1, np.float32),
                np.zeros((2, config.EMBEDDING_DIM), np.float32)):
        with pytest.raises(InferenceServerException):
            client.search_vector(bad)
        # сервер продолжает работать: следующий корректный запрос успешен
        assert client.search_vector(good)[0] == SELF_TEST[0]["id"]


def test_triton_matches_local_faiss(client):
    """Один и тот же вектор в локальный FAISS и в Triton даёт одинаковые ID в том же порядке."""
    index = faiss.read_index(str(config.INDEX_PATH))
    for q in load_eval_queries()[:20]:
        v = encode_one(q["query"])
        _, local = index.search(v.reshape(1, -1), 5)
        assert client.search_vector(v).tolist() == local[0].tolist()


# --- Проверка 1: известный объект находит сам себя ---------------------------

def test_self_test_has_enough_items():
    assert len(SELF_TEST) >= 10
    assert len({x["id"] for x in SELF_TEST}) == len(SELF_TEST)


@pytest.mark.parametrize("item", SELF_TEST, ids=lambda x: f"id{x['id']}")
def test_known_object_finds_itself(client, catalog_ids, item):
    text = load_catalog().at[item["id"], "text"]  # читаем исходный текст из каталога
    vec = encode_one(text)  # и заново вычисляем эмбеддинг
    ids = client.search_vector(vec).tolist()
    assert len(ids) == 5 and set(ids) <= catalog_ids
    assert ids[0] == item["id"], f"{text!r}: вернулся {ids}"


# --- Проверка 2: новый запрос находит подходящий объект ----------------------

def test_hit_at_5_new_queries(client):
    queries = load_eval_queries()
    catalog = load_catalog()
    texts = set(catalog["text"])
    for q in queries:  # запросов нет в каталоге в таком виде; ожидаемые ID — есть
        assert q["query"] not in texts
        assert all(i in catalog.index for i in q["expected_ids"])
        assert q.get("reason"), "у каждого запроса заранее записано объяснение выбора ID"
    results = run_queries(client, queries)
    h10 = hit_at_5(results[:10])
    h_all = hit_at_5(results)
    single = [r for r in results if len(r.expected_ids) == 1]
    h_single = hit_at_5(single)
    print(
        f"\nHit@5 первые 10 = {h10:.2f}; все {len(results)} = {h_all:.3f}; "
        f"только single-expected ({len(single)}) = {h_single:.3f}"
    )
    os.makedirs(config.ROOT / "reports", exist_ok=True)
    (config.ROOT / "reports" / "pytest_hit_at_5.json").write_text(
        json.dumps(
            {
                "hit@5_first10": h10,
                "hit@5_all": h_all,
                "hit@5_single_expected": h_single,
                "n": len(results),
                "n_single_expected": len(single),
            },
            indent=2,
        )
    )
    assert len(results) >= 10
    # В задании минимального Hit@5 нет; пороги — защита от регресса качества.
    assert h10 >= config.HIT_AT_5_FIRST10_MIN, f"Hit@5 first10={h10} < {config.HIT_AT_5_FIRST10_MIN}"
    assert h_single >= config.HIT_AT_5_SINGLE_MIN, (
        f"Hit@5 single-expected={h_single} < {config.HIT_AT_5_SINGLE_MIN}"
    )
