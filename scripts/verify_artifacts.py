"""Сверка локальных артефактов с закоммиченными контрольными суммами.

Проверяет:
  1) sha256 файлов catalog.parquet и faiss.index (faiss.manifest.json);
  2) content-digest каталога (строки id\\ttext) против selection.json.

Если file-sha256 индекса не совпал (другая CPU/библиотека), поиск всё равно
может быть корректен: прогоните pytest (test_triton_matches_local_faiss,
test_known_object_finds_itself). Content-digest каталога при том же отборе
должен совпадать всегда.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simsearch import config  # noqa: E402


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def catalog_content_sha256(path: Path) -> str:
    cat = pd.read_parquet(path)
    payload = "\n".join(f"{int(i)}\t{t}" for i, t in zip(cat["id"], cat["text"]))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--allow-index-mismatch",
        action="store_true",
        help="не считать ошибкой отличие sha256 индекса (эмбеддинги могут чуть отличаться)",
    )
    args = ap.parse_args()

    manifest = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    selection = json.loads(config.SELECTION_PATH.read_text(encoding="utf-8"))
    ok = True

    for name, key, path in (
        ("catalog.parquet", "catalog_sha256", config.CATALOG_PATH),
        ("faiss.index", "index_sha256", config.INDEX_PATH),
    ):
        if not path.exists():
            print(f"{name:16s} MISSING {path}")
            ok = False
            continue
        got = file_sha256(path)
        expected = manifest[key]
        same = got == expected
        if name == "faiss.index" and not same and args.allow_index_mismatch:
            print(f"{name:16s} DIFF (allowed) got={got} expected={expected}")
        else:
            ok &= same
            print(f"{name:16s} {'OK ' if same else 'DIFF'} {got}")
            if not same:
                print(f"{'':16s} expected {expected}")

    if config.CATALOG_PATH.exists():
        content = catalog_content_sha256(config.CATALOG_PATH)
        expected_content = selection.get("catalog_content_sha256", selection["catalog_sha256"])
        same = content == expected_content
        ok &= same
        print(f"{'catalog content':16s} {'OK ' if same else 'DIFF'} {content}")
        if not same:
            print(f"{'':16s} expected {expected_content}")
        print(
            "note: selection.json.catalog_content_sha256 (alias catalog_sha256) — "
            "digest строк id\\ttext; faiss.manifest.json.catalog_sha256 — sha256 файла parquet"
        )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
