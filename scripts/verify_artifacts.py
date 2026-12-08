"""Проверяет, что локальные catalog.parquet и faiss.index совпадают с закоммиченными контрольными суммами."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"


def sha256(p: Path) -> str:
    d = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            d.update(chunk)
    return d.hexdigest()


m = json.loads((ART / "faiss.manifest.json").read_text(encoding="utf-8"))
ok = True
for name, key in (("catalog.parquet", "catalog_sha256"), ("faiss.index", "index_sha256")):
    got = sha256(ART / name)
    same = got == m[key]
    ok &= same
    print(f"{name:16s} {'OK ' if same else 'DIFF'} {got}")
sys.exit(0 if ok else 1)
