"""Клиент: кодирует текст той же моделью, что и при сборке индекса, и отправляет
в Triton только вектор. По возвращённым ID открывает тексты из catalog.parquet.

    python -m simsearch.client "How do I undo the last git commit?"
    python -m simsearch.client --id 417          # найти объект каталога по его ID
    python -m simsearch.client --bad-dim         # проверка отказа на неверной размерности
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache

import numpy as np
import pandas as pd
import tritonclient.http as httpclient
from tritonclient.utils import InferenceServerException

from . import config


class NeighborsClient:
    def __init__(self, url: str = config.TRITON_URL_DEFAULT, model: str = config.TRITON_MODEL_NAME):
        self.model = model
        self.client = httpclient.InferenceServerClient(url=url)

    def is_ready(self) -> bool:
        try:
            return self.client.is_server_ready() and self.client.is_model_ready(self.model)
        except Exception:
            return False

    def search_vector(self, vec: np.ndarray) -> np.ndarray:
        vec = np.ascontiguousarray(vec, dtype=np.float32)
        inp = httpclient.InferInput("EMBEDDING", list(vec.shape), "FP32")
        inp.set_data_from_numpy(vec)
        out = httpclient.InferRequestedOutput("NEIGHBOR_IDS")
        res = self.client.infer(self.model, inputs=[inp], outputs=[out])
        return res.as_numpy("NEIGHBOR_IDS")

    def search_vector_raw(self, vec: np.ndarray) -> dict:
        """То же, но возвращает сырой JSON-ответ сервера (для README)."""
        vec = np.ascontiguousarray(vec, dtype=np.float32)
        inp = httpclient.InferInput("EMBEDDING", list(vec.shape), "FP32")
        inp.set_data_from_numpy(vec, binary_data=False)
        out = httpclient.InferRequestedOutput("NEIGHBOR_IDS", binary_data=False)
        return self.client.infer(self.model, inputs=[inp], outputs=[out]).get_response()

    def search_text(self, text: str) -> np.ndarray:
        from .encoder import encode_one

        return self.search_vector(encode_one(text))


@lru_cache(maxsize=1)
def load_catalog() -> pd.DataFrame:
    return pd.read_parquet(config.CATALOG_PATH).set_index("id")


def lookup(ids) -> list[str]:
    cat = load_catalog()
    return [cat.at[int(i), "text"] for i in ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="текст запроса")
    ap.add_argument("--id", type=int, help="взять запрос из каталога по ID")
    ap.add_argument("--url", default=config.TRITON_URL_DEFAULT)
    ap.add_argument("--raw", action="store_true", help="показать сырой JSON-ответ сервера")
    ap.add_argument("--bad-dim", action="store_true", help="отправить вектор неверной размерности")
    args = ap.parse_args()

    client = NeighborsClient(args.url)

    if args.bad_dim:
        bad = np.zeros(config.EMBEDDING_DIM + 1, dtype=np.float32)
        try:
            client.search_vector(bad)
            print("ОШИБКА: сервер принял вектор неверной размерности")
        except InferenceServerException as e:
            print(f"Сервер отклонил вектор размерности {bad.size}: {e}")
        args.text = args.text or "How do I undo the last git commit?"

    if args.id is not None:
        args.text = lookup([args.id])[0]
    if not args.text:
        ap.error("нужен текст или --id")

    from .encoder import encode_one

    vec = encode_one(args.text)
    print(f"Запрос: {args.text!r}  (вектор FP32[{vec.size}])")
    if args.raw:
        raw = client.search_vector_raw(vec)
        print("Ответ сервера:", json.dumps(raw, ensure_ascii=False, indent=2))
        ids = raw["outputs"][0]["data"]
    else:
        ids = client.search_vector(vec).tolist()
    print(f"NEIGHBOR_IDS: {ids}")
    for rank, (i, t) in enumerate(zip(ids, lookup(ids)), 1):
        print(f"  {rank}. [{i}] {t}")


if __name__ == "__main__":
    main()
