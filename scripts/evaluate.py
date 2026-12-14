"""Шаг 5. Обе проверки на полном каталоге через запущенный Triton + отчёт reports/eval_report.md."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch  # noqa: F401  # до faiss (см. build_index.py)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simsearch import config  # noqa: E402
from simsearch.client import NeighborsClient, load_catalog  # noqa: E402
from simsearch.encoder import encode_one  # noqa: E402
from simsearch.evaluate import describe, hit_at_5, load_eval_queries, load_self_test, run_queries  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=config.TRITON_URL_DEFAULT)
    args = ap.parse_args()
    client = NeighborsClient(args.url)
    assert client.is_ready(), "Triton не готов"
    cat = load_catalog()
    out_dir = config.ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    md = ["# Результаты проверок на полном каталоге (100 000)\n"]

    # --- Проверка 1 -------------------------------------------------------------
    md.append("## 1. Известный объект находит сам себя\n")
    md.append("| ID | Текст (заново закодирован) | Ответ Triton | Первый = ID? |\n|---|---|---|---|")
    ok = 0
    for item in load_self_test():
        ids = client.search_vector(encode_one(cat.at[item["id"], "text"])).tolist()
        passed = ids[0] == item["id"]
        ok += passed
        md.append(f"| {item['id']} | {cat.at[item['id'], 'text']} | {ids} | {'да' if passed else 'НЕТ'} |")
    md.append(f"\nПрошло: **{ok} из {len(load_self_test())}**\n")
    print(f"Проверка 1: {ok}/{len(load_self_test())}")

    # --- Проверка 2 -------------------------------------------------------------
    queries = load_eval_queries()
    results = run_queries(client, queries)
    with open(out_dir / "eval_results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"query": r.query, "expected_ids": r.expected_ids, "returned_ids": r.returned_ids,
                                "hit": r.hit, "rank": r.rank}, ensure_ascii=False) + "\n")
    h10, h_all = hit_at_5(results[:10]), hit_at_5(results)
    single = [r for r in results if len(r.expected_ids) == 1]
    ranks = Counter(r.rank for r in results)
    h_single = hit_at_5(single)
    print(f"Проверка 2: Hit@5 single-expected ({len(single)}) = {h_single:.3f}, "
          f"первые 10 = {h10:.2f}, все {len(results)} = {h_all:.3f}")

    md.append("## 2. Новые запросы: Hit@5\n")
    md.append(
        "Основная (честная) метрика — **Hit@5 на запросах с одним ожидаемым ID**: "
        "у популярных канонических вопросов в каталоге сотни помеченных дубликатов, "
        "и Hit@5 по всем 500 получается завышенным.\n"
    )
    md.append(
        f"- Запросы с одним ожидаемым ID ({len(single)} шт.): **Hit@5 = {h_single:.3f}** ← основная"
    )
    md.append(f"- Первые 10 запросов: **Hit@5 = {h10:.2f}** ({sum(r.hit for r in results[:10])}/10)")
    md.append(f"- Все {len(results)} отложенных запросов: **Hit@5 = {h_all:.3f}** (верхняя оценка)")
    md.append("- Позиция первого верного ответа: " + ", ".join(
        f"{k if k else 'нет в топ-5'}: {ranks[k]}" for k in [1, 2, 3, 4, 5, None]) + "\n")
    md.append("| # | Запрос | Ожидаемые ID | Ответ Triton | Hit |\n|---|---|---|---|---|")
    for n, r in enumerate(results[:10]):
        exp = r.expected_ids if len(r.expected_ids) <= 4 else r.expected_ids[:4] + ["…"]
        md.append(f"| {n} | {r.query} | {exp} | {r.returned_ids} | {'✔' if r.hit else '✘'} |")

    md.append("\n### Разбор: удачный ответ\n")
    good = next(r for r in results[:10] if r.rank == 1)
    md.append("```\n" + describe(good) + "\n```")
    md.append("\n### Разбор: промах\n")
    miss = next(r for r in results if not r.hit)
    md.append("```\n" + describe(miss) + "\n```")
    (out_dir / "eval_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(
        {"self_test_passed": ok, "self_test_total": len(load_self_test()),
         "hit@5_single_expected": h_single, "n_single_expected": len(single),
         "hit@5_first10": h10, "hit@5_all": h_all, "n_queries": len(results),
         "rank_histogram": {str(k): v for k, v in ranks.items()}}, indent=2), encoding="utf-8")
    print(f"Отчёт: {out_dir / 'eval_report.md'}")


if __name__ == "__main__":
    main()
