"""Скачать готовые catalog.parquet + faiss.index и сверить sha256.

Источник (по приоритету):
  1) аргумент --url
  2) SIMSEARCH_ARTIFACTS_URL / simsearch.config.ARTIFACTS_ARCHIVE_URL

Архив: tar.gz с файлами catalog.parquet и faiss.index (в корне или в artifacts/).
После распаковки вызывается verify_artifacts.py.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from simsearch import config  # noqa: E402


def extract_archive(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        wanted = {"catalog.parquet", "faiss.index"}
        found: dict[str, tarfile.TarInfo] = {}
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if name in wanted:
                found[name] = member
        missing = wanted - found.keys()
        if missing:
            raise SystemExit(f"В архиве нет файлов: {sorted(missing)}")
        dest.mkdir(parents=True, exist_ok=True)
        for name, member in found.items():
            member.name = name  # плоская распаковка в artifacts/
            tar.extract(member, path=dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default=config.ARTIFACTS_ARCHIVE_URL or None)
    ap.add_argument("--archive", type=Path, help="локальный tar.gz вместо скачивания")
    ap.add_argument("--out", type=Path, default=config.ARTIFACTS_DIR)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    if args.archive is None and not args.url:
        print(
            "URL не задан. Либо соберите индекс:\n"
            "  python scripts/prepare_data.py && python scripts/build_index.py\n"
            "либо выставьте SIMSEARCH_ARTIFACTS_URL / --url на tar.gz с артефактами.",
            file=sys.stderr,
        )
        return 2

    archive_path = args.archive
    tmp: Path | None = None
    if archive_path is None:
        tmp = args.out / "_artifacts_download.tar.gz"
        args.out.mkdir(parents=True, exist_ok=True)
        print(f"Скачиваю {args.url} → {tmp}")
        with urllib.request.urlopen(args.url) as resp, open(tmp, "wb") as f:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
        archive_path = tmp

    print(f"Распаковываю {archive_path} → {args.out}")
    extract_archive(archive_path, args.out)
    if tmp is not None:
        tmp.unlink(missing_ok=True)

    if args.skip_verify:
        return 0
    return subprocess.call([sys.executable, str(ROOT / "scripts" / "verify_artifacts.py")])


if __name__ == "__main__":
    raise SystemExit(main())
