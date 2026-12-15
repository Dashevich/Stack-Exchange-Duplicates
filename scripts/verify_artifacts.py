"""Сверка локальных артефактов с ЭТАЛОННЫМИ контрольными суммами.

Эталон — artifacts/expected_checksums.json. Его не пишет ни prepare_data.py,
ни build_index.py (они обновляют selection.json и faiss.manifest.json — это
описание последней сборки, а не эталон). Поэтому сверка имеет смысл и сразу
после пересборки: если отбор или индекс изменились, verify это покажет.

Проверяет:
  1) sha256 файлов catalog.parquet и faiss.index;
  2) content-digest каталога (строки id\\ttext);
  3) что faiss.manifest.json / selection.json последней сборки согласуются с файлами.

Если file-sha256 индекса не совпал (другая CPU/библиотека), поиск всё равно
может быть корректен: прогоните pytest (test_triton_matches_local_faiss,
test_known_object_finds_itself) и используйте --allow-index-mismatch.
Content-digest каталога при том же отборе должен совпадать всегда.

Обновить эталон (осознанно, после проверки новой сборки):
    python scripts/verify_artifacts.py --update-expected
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


def report(name: str, got: str, expected: str, allowed: bool = False) -> bool:
    same = got == expected
    if same:
        print(f"{name:16s} OK   {got}")
    else:
        print(f"{name:16s} {'DIFF (allowed)' if allowed else 'DIFF'} got={got}")
        print(f"{'':16s} expected {expected}")
    return same or allowed


def update_expected() -> int:
    for p in (config.CATALOG_PATH, config.INDEX_PATH):
        if not p.exists():
            print(f"нет {p}: сначала соберите или скачайте артефакты", file=sys.stderr)
            return 1
    import faiss

    index = faiss.read_index(str(config.INDEX_PATH))
    old = json.loads(config.EXPECTED_CHECKSUMS_PATH.read_text(encoding="utf-8"))
    new = {
        "_comment": old.get("_comment", ""),
        "catalog_file": config.CATALOG_PATH.name,
        "catalog_file_sha256": file_sha256(config.CATALOG_PATH),
        "catalog_content_sha256": catalog_content_sha256(config.CATALOG_PATH),
        "index_file": config.INDEX_PATH.name,
        "index_sha256": file_sha256(config.INDEX_PATH),
        "index_bytes": config.INDEX_PATH.stat().st_size,
        "n_vectors": int(index.ntotal),
        "dim": int(index.d),
    }
    config.EXPECTED_CHECKSUMS_PATH.write_text(
        json.dumps(new, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Эталон обновлён: {config.EXPECTED_CHECKSUMS_PATH}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--allow-index-mismatch",
        action="store_true",
        help="не считать ошибкой отличие sha256 индекса (эмбеддинги могут чуть отличаться)",
    )
    ap.add_argument(
        "--update-expected",
        action="store_true",
        help="записать текущие хеши как новый эталон (только осознанно!)",
    )
    args = ap.parse_args()
    if args.update_expected:
        return update_expected()

    expected = json.loads(config.EXPECTED_CHECKSUMS_PATH.read_text(encoding="utf-8"))
    ok = True

    if not config.CATALOG_PATH.exists():
        print(f"{'catalog.parquet':16s} MISSING {config.CATALOG_PATH}")
        ok = False
    else:
        cat_file = file_sha256(config.CATALOG_PATH)
        ok &= report("catalog.parquet", cat_file, expected["catalog_file_sha256"])
        content = catalog_content_sha256(config.CATALOG_PATH)
        ok &= report("catalog content", content, expected["catalog_content_sha256"])

    if not config.INDEX_PATH.exists():
        print(f"{'faiss.index':16s} MISSING {config.INDEX_PATH}")
        ok = False
    else:
        idx = file_sha256(config.INDEX_PATH)
        ok &= report("faiss.index", idx, expected["index_sha256"], args.allow_index_mismatch)

    # Согласованность описаний последней сборки с файлами на диске
    # (ловит ситуацию «файлы пересобраны, а манифест/selection остались старыми»).
    if config.MANIFEST_PATH.exists() and config.INDEX_PATH.exists() and config.CATALOG_PATH.exists():
        man = json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
        ok &= report("manifest↔index", idx, man["index_sha256"])
        ok &= report("manifest↔catalog", cat_file, man["catalog_sha256"])
    if config.SELECTION_PATH.exists() and config.CATALOG_PATH.exists():
        sel = json.loads(config.SELECTION_PATH.read_text(encoding="utf-8"))
        ok &= report("selection↔catalog", content, sel["catalog_content_sha256"])

    print(f"эталон: {config.EXPECTED_CHECKSUMS_PATH.relative_to(ROOT)}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
