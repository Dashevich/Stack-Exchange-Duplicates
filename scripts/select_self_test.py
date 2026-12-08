"""Шаг 3. Отбор объектов для проверки «известный объект находит сам себя» и учёт дублей.

Сначала по всему каталогу считается, у скольких объектов второй сосед почти
неотличим от первого (близнецы по эмбеддингу). Затем в детерминированном
порядке (sha256 от ID) берутся 12 объектов с однозначным первым ответом:
локальный FAISS возвращает сам объект первым, а зазор между косинусом
к себе (≈1.0) и ко второму соседу не меньше MIN_GAP.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simsearch import config  # noqa: E402

N_SELF_TEST = 12
MIN_GAP = 0.02
TWIN_THRESHOLD = 0.9999  # косинус, начиная с которого векторы считаем совпадающими


def main() -> None:
    index = faiss.read_index(str(config.INDEX_PATH))
    catalog = pd.read_parquet(config.CATALOG_PATH).set_index("id")
    ids = faiss.vector_to_array(index.id_map)
    vecs = index.index.reconstruct_n(0, index.ntotal)

    scores, nbrs = index.search(vecs, 2)
    self_first = nbrs[:, 0] == ids
    twins = scores[:, 1] >= TWIN_THRESHOLD
    gap = scores[:, 0] - scores[:, 1]
    print(f"Объектов: {len(ids):,}")
    print(f"Первым находится сам объект: {self_first.sum():,} ({self_first.mean():.2%})")
    print(f"Есть близнец (cos второго соседа ≥ {TWIN_THRESHOLD}): {twins.sum():,}")
    print(f"Зазор top1-top2 < {MIN_GAP}: {(gap < MIN_GAP).sum():,}")

    examples = []
    for row in np.flatnonzero(twins)[:5]:
        a, b = int(ids[row]), int(nbrs[row, 1])
        examples.append({"id": a, "text": catalog.at[a, "text"], "twin_id": b, "twin_text": catalog.at[b, "text"],
                         "cos": float(scores[row, 1])})

    order = sorted(range(len(ids)), key=lambda r: hashlib.sha256(str(int(ids[r])).encode()).hexdigest())
    chosen = []
    for r in order:
        if self_first[r] and gap[r] >= MIN_GAP:
            i = int(ids[r])
            chosen.append({"id": i, "text": catalog.at[i, "text"],
                           "cos_self": round(float(scores[r, 0]), 6), "cos_second": round(float(scores[r, 1]), 6),
                           "second_id": int(nbrs[r, 1])})
        if len(chosen) == N_SELF_TEST:
            break

    out = {
        "rule": f"sha256(str(id)) по возрастанию; берём объекты, где FAISS даёт сам объект первым и "
                f"cos(self) - cos(2-й сосед) >= {MIN_GAP}",
        "catalog_stats": {
            "n": int(len(ids)),
            "self_first": int(self_first.sum()),
            "twins_cos_ge_0_9999": int(twins.sum()),
            "gap_lt_min_gap": int((gap < MIN_GAP).sum()),
            "twin_examples": examples,
        },
        "items": chosen,
    }
    config.SELF_TEST_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for c in chosen:
        print(f"  [{c['id']}] {c['text']}  (cos2={c['cos_second']:.3f})")
    for e in examples:
        print(f"  близнецы: [{e['id']}] {e['text']!r} ~ [{e['twin_id']}] {e['twin_text']!r}  cos={e['cos']:.5f}")
    print(f"Сохранено: {config.SELF_TEST_PATH}")


if __name__ == "__main__":
    main()
