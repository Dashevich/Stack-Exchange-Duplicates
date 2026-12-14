"""Упаковать catalog.parquet + faiss.index в tar.gz для выкладки (Release / HF).

Пример:
  python scripts/pack_artifacts.py
  # → artifacts/simsearch-artifacts.tar.gz
  # затем: gh release upload v1 artifacts/simsearch-artifacts.tar.gz
  # и прописать URL в SIMSEARCH_ARTIFACTS_URL / config.ARTIFACTS_ARCHIVE_URL
"""
from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simsearch import config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=config.ARTIFACTS_DIR / "simsearch-artifacts.tar.gz",
    )
    args = ap.parse_args()

    files = [config.CATALOG_PATH, config.INDEX_PATH]
    missing = [p for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"Сначала соберите артефакты, нет: {missing}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=path.name)
    size_mib = args.out.stat().st_size / (1024 * 1024)
    print(f"Архив: {args.out} ({size_mib:.1f} MiB)")
    print("Контрольные суммы — в artifacts/faiss.manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
