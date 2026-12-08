"""Общий код обеих проверок поиска: используется и pytest-тестами, и scripts/evaluate.py."""
from __future__ import annotations

import json
from dataclasses import dataclass

from . import config
from .client import NeighborsClient, load_catalog
from .encoder import encode


def load_eval_queries() -> list[dict]:
    with open(config.EVAL_QUERIES_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_self_test() -> list[dict]:
    return json.loads(config.SELF_TEST_PATH.read_text(encoding="utf-8"))["items"]


@dataclass
class QueryResult:
    query: str
    expected_ids: list[int]
    returned_ids: list[int]

    @property
    def hit(self) -> bool:
        return bool(set(self.expected_ids) & set(self.returned_ids))

    @property
    def rank(self) -> int | None:
        for r, i in enumerate(self.returned_ids, 1):
            if i in self.expected_ids:
                return r
        return None


def run_queries(client: NeighborsClient, queries: list[dict], batch: int = 256) -> list[QueryResult]:
    """Кодируем запросы партиями (быстрее), но в Triton отправляем по одному — по контракту FP32[D]."""
    results = []
    for s in range(0, len(queries), batch):
        chunk = queries[s : s + batch]
        vecs = encode([q["query"] for q in chunk])
        for q, v in zip(chunk, vecs):
            ids = client.search_vector(v).tolist()
            results.append(QueryResult(q["query"], q["expected_ids"], ids))
    return results


def hit_at_5(results: list[QueryResult]) -> float:
    return sum(r.hit for r in results) / len(results)


def describe(result: QueryResult) -> str:
    cat = load_catalog()
    lines = [f"Запрос: {result.query}", "Ожидаемые:"]
    lines += [f"  [{i}] {cat.at[i, 'text']}" for i in result.expected_ids[:5]]
    lines.append("Ответ сервера:")
    for r, i in enumerate(result.returned_ids, 1):
        mark = "✔" if i in result.expected_ids else " "
        lines.append(f"  {r}. {mark} [{i}] {cat.at[i, 'text']}")
    return "\n".join(lines)
