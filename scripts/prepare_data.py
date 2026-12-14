"""Шаг 1. Детерминированный отбор 100 000 уникальных заголовков и присвоение постоянных ID.

Правило отбора (записано также в README, artifacts/selection.json и faiss.manifest.json):
  1. Берём файл title-title-pair зафиксированной ревизии датасета.
  2. Каждый заголовок проходит preprocess() (NFC + схлопывание пробелов).
  3. Ключ дедупликации: casefold, все не-буквенно-цифровые символы -> пробел.
     Заголовки с одинаковым ключом считаются одним объектом (так убираем
     различия только в регистре/пунктуации, которые дали бы почти одинаковые
     эмбеддинги). Отображаемый текст — лексикографически минимальный вариант.
  4. Пары упорядочиваются по sha256(ключ1 \t ключ2). Первые N_EVAL_PAIRS пар,
     где вопросы не пересекаются с уже отобранными, откладываются под проверку:
     title2 — запрос (в каталог НЕ попадает), title1 — обязательно в каталоге.
  5. Остальные ключи (кроме запросов) сортируются по sha256(ключ); каталог
     дополняется до 100 000 объектов.
  6. ID = позиция в каталоге, отсортированном по sha256(ключ): 0..99 999.
Ни случайных чисел, ни зависимости от порядка строк в файле нет.

После записи eval_queries.jsonl поверх накладываются пояснения из
data/eval_reason_overrides.json (если файл есть) — чтобы у первых запросов
были индивидуальные «почему этот ID», как требует проверка 2.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simsearch import config  # noqa: E402
from simsearch.encoder import dedup_key, preprocess  # noqa: E402


def h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main() -> None:
    path = hf_hub_download(
        config.DATASET_REPO,
        config.DATASET_FILE,
        repo_type="dataset",
        revision=config.DATASET_REVISION,
    )
    df = pd.read_parquet(path)
    print(f"Источник: {config.DATASET_REPO}@{config.DATASET_REVISION[:10]} / {config.DATASET_FILE}")
    print(f"Пар в файле: {len(df):,}")

    variants: dict[str, set[str]] = defaultdict(set)
    neighbors: dict[str, set[str]] = defaultdict(set)
    pairs: set[tuple[str, str]] = set()
    for t1, t2 in zip(df["title1"], df["title2"]):
        t1, t2 = preprocess(t1), preprocess(t2)
        k1, k2 = dedup_key(t1), dedup_key(t2)
        if not k1 or not k2:
            continue
        variants[k1].add(t1)
        variants[k2].add(t2)
        if k1 != k2:
            neighbors[k1].add(k2)
            neighbors[k2].add(k1)
            pairs.add((k1, k2))
    display = {k: min(v) for k, v in variants.items()}
    print(f"Уникальных заголовков после дедупликации: {len(display):,}")

    # --- откладываем пары под проверку "новый запрос" -----------------------
    used: set[str] = set()
    eval_pairs: list[tuple[str, str]] = []
    for k1, k2 in sorted(pairs, key=lambda p: h(p[0] + "\t" + p[1])):
        if k1 in used or k2 in used:
            continue
        eval_pairs.append((k2, k1))  # (запрос, обязательная цель)
        used.update((k1, k2))
        if len(eval_pairs) == config.N_EVAL_PAIRS:
            break
    query_keys = {q for q, _ in eval_pairs}
    target_keys = {t for _, t in eval_pairs}

    # --- набираем каталог -----------------------------------------------------
    rest = sorted((k for k in display if k not in query_keys and k not in target_keys), key=h)
    catalog_keys = sorted(target_keys | set(rest[: config.CATALOG_SIZE - len(target_keys)]), key=h)
    assert len(catalog_keys) == config.CATALOG_SIZE
    key2id = {k: i for i, k in enumerate(catalog_keys)}

    catalog = pd.DataFrame(
        {
            "id": pd.Series(range(len(catalog_keys)), dtype="int64"),
            "text": [display[k] for k in catalog_keys],
            "dedup_key": catalog_keys,
        }
    )
    assert catalog["id"].is_unique and catalog["dedup_key"].is_unique
    config.ARTIFACTS_DIR.mkdir(exist_ok=True)
    catalog.to_parquet(config.CATALOG_PATH, index=False)

    # --- запросы для проверки 2 ---------------------------------------------
    config.DATA_DIR.mkdir(exist_ok=True)
    overrides_path = config.DATA_DIR / "eval_reason_overrides.json"
    overrides: dict[str, str] = {}
    if overrides_path.exists():
        overrides = json.loads(overrides_path.read_text(encoding="utf-8"))

    with open(config.EVAL_QUERIES_PATH, "w", encoding="utf-8") as f:
        for q, t in eval_pairs:
            assert q not in key2id  # запроса нет в индексе
            # Ожидаемые ID: все вопросы каталога, которые Stack Exchange
            # пометил как дубликат запроса (минимум — обязательная цель t).
            exp = sorted({key2id[n] for n in neighbors[q] if n in key2id})
            assert key2id[t] in exp
            query_text = display[q]
            primary = display[t]
            primary_id = key2id[t]
            if query_text in overrides:
                reason = overrides[query_text]
            else:
                reason = (
                    f"Дубликат по разметке Stack Exchange: ожидаемый «{primary}» "
                    f"(ID {primary_id}) помечен сообществом как дубликат запроса; "
                    f"в каталоге таких целей {len(exp)}."
                )
            f.write(
                json.dumps(
                    {
                        "query": query_text,
                        "expected_ids": exp,
                        "expected_texts": [display[catalog_keys[i]] for i in exp],
                        "reason": reason,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # content-digest строк id\ttext (не путать с file-sha256 parquet в манифесте)
    digest = h("\n".join(f"{i}\t{t}" for i, t in zip(catalog["id"], catalog["text"])))
    sel = {
        "dataset": config.DATASET_REPO,
        "dataset_revision": config.DATASET_REVISION,
        "dataset_file": config.DATASET_FILE,
        "n_pairs_in_file": int(len(df)),
        "n_unique_titles": len(display),
        "catalog_size": len(catalog),
        "n_eval_queries": len(eval_pairs),
        "catalog_content_sha256": digest,
        "catalog_sha256": digest,  # alias для совместимости со старыми ссылками
    }
    config.SELECTION_PATH.write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(json.dumps(sel, indent=2, ensure_ascii=False))
    print(f"Каталог: {config.CATALOG_PATH}\nЗапросы: {config.EVAL_QUERIES_PATH}")


if __name__ == "__main__":
    main()
