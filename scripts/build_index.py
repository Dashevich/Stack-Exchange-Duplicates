"""Шаг 2. Эмбеддинги каталога и точный FAISS-индекс по косинусной близости.

Мера близости: косинус. Векторы каталога и запроса нормируются к длине 1,
поэтому косинус = скалярное произведение, и используется точный
IndexFlatIP (полный перебор на CPU, без приближений). all-MiniLM-L6-v2
обучалась с косинусной целевой функцией, поэтому эта мера для неё родная.

ID в индексе задаются явно (IndexIDMap2) и равны столбцу id в catalog.parquet.

    python scripts/build_index.py              # полный каталог (100 000)
    python scripts/build_index.py --limit 1000 # прототип
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch  # noqa: F401  # до faiss: иначе две OpenMP-библиотеки конфликтуют и кодирование замедляется в ~80 раз
import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simsearch import config  # noqa: E402
from simsearch.encoder import encode, get_model  # noqa: E402


def sha256_file(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


def peak_rss_mib() -> float | None:
    """Пиковый объём памяти процесса (Windows: PeakWorkingSetSize, Linux/macOS: ru_maxrss)."""
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == "darwin" else r / 2**10
    except ImportError:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE  # иначе псевдо-хэндл -1 обрезается
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return c.PeakWorkingSetSize / 2**20
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="взять только первые N ID (прототип)")
    ap.add_argument("--chunk", type=int, default=10_000, help="размер партии для кодирования")
    ap.add_argument("--out", type=Path, default=config.INDEX_PATH)
    args = ap.parse_args()

    catalog = pd.read_parquet(config.CATALOG_PATH)
    if args.limit:
        catalog = catalog[catalog["id"] < args.limit]
    ids = catalog["id"].to_numpy(dtype=np.int64)
    texts = catalog["text"].tolist()

    index = faiss.IndexIDMap2(faiss.IndexFlatIP(config.EMBEDDING_DIM))

    get_model()  # загрузка модели не входит в замер времени
    t0 = time.perf_counter()
    for start in range(0, len(texts), args.chunk):
        emb = encode(  # batch_size=64 — самый быстрый на CPU
            texts[start : start + args.chunk], batch_size=64
        )
        index.add_with_ids(emb, ids[start : start + args.chunk])
        done = start + len(emb)
        el = time.perf_counter() - t0
        print(f"  {done:>7,}/{len(texts):,}  {el:6.1f} c  ({done / el:,.0f} текстов/с)", flush=True)
    build_s = time.perf_counter() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.out))

    stored_ids = faiss.vector_to_array(index.id_map)
    manifest = {
        "n_vectors": int(index.ntotal),
        "dim": int(index.d),
        "n_unique_ids": int(np.unique(stored_ids).size),
        "metric": "cosine (L2-нормированные векторы + inner product, faiss.IndexFlatIP)",
        "index_type": "IndexIDMap2(IndexFlatIP)",
        "model": config.MODEL_NAME,
        "model_revision": config.MODEL_REVISION,
        "preprocessing": "Unicode NFC, схлопывание пробелов, strip; "
        "токенизатор модели (lowercase, max_seq_length=256); mean pooling; L2-нормировка",
        "index_file": args.out.name,
        "index_bytes": args.out.stat().st_size,
        "index_sha256": sha256_file(args.out),
        "catalog_file": config.CATALOG_PATH.name,
        "catalog_sha256": sha256_file(config.CATALOG_PATH),
        "build_seconds": round(build_s, 1),
        "build_peak_rss_mib": round(peak_rss_mib() or 0),
        "versions": {
            "python": platform.python_version(),
            "faiss": faiss.__version__,
            "numpy": np.__version__,
        },
    }
    try:
        import sentence_transformers
        import torch
        import transformers

        manifest["versions"].update(
            torch=torch.__version__,
            transformers=transformers.__version__,
            sentence_transformers=sentence_transformers.__version__,
        )
    except ImportError:
        pass
    manifest_path = args.out.with_name(args.out.stem + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nВекторов: {manifest['n_vectors']:,}")
    print(f"Размерность: {manifest['dim']}")
    print(f"Уникальных ID: {manifest['n_unique_ids']:,}")
    print(f"Время кодирования: {build_s:.1f} c, размер индекса: {manifest['index_bytes'] / 2**20:.1f} МиБ")
    print(f"Пик памяти процесса сборки: {manifest['build_peak_rss_mib']} МиБ")
    print(f"Индекс: {args.out}\nМанифест: {manifest_path}")


if __name__ == "__main__":
    main()
