"""Triton Python backend: точный поиск 5 ближайших соседей во FAISS-индексе.

Индекс загружается в память один раз в initialize() и используется всеми
последующими запросами. Эмбеддинги сервер не считает: клиент присылает готовый вектор.
"""
import json
import os
import time

import faiss
import numpy as np
import triton_python_backend_utils as pb_utils

TOP_K = 5


class TritonPythonModel:
    def initialize(self, args):
        cfg = json.loads(args["model_config"])
        index_dir = cfg["parameters"]["index_dir"]["string_value"]
        self.index_path = os.path.join(index_dir, os.environ.get("INDEX_FILE") or "faiss.index")

        self.dim = int(next(i for i in cfg["input"] if i["name"] == "EMBEDDING")["dims"][0])

        t0 = time.perf_counter()
        self.index = faiss.read_index(self.index_path)
        load_s = time.perf_counter() - t0
        if self.index.d != self.dim:
            raise ValueError(f"index dim {self.index.d} != config dim {self.dim}")
        if self.index.ntotal < TOP_K:
            raise ValueError(f"index has only {self.index.ntotal} vectors")

        pb_utils.Logger.log_info(
            f"[neighbors] loaded FAISS index {self.index_path}: "
            f"ntotal={self.index.ntotal}, dim={self.index.d}, "
            f"type={type(self.index).__name__}, load_time={load_s:.2f}s"
        )

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                emb = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
                # Triton уже проверил форму по config.pbtxt; проверяем повторно на случай
                # изменения конфигурации и отсекаем NaN/inf.
                if emb.shape != (self.dim,):
                    raise ValueError(f"EMBEDDING must have shape [{self.dim}], got {list(emb.shape)}")
                if not np.all(np.isfinite(emb)):
                    raise ValueError("EMBEDDING contains NaN or Inf")
                query = np.ascontiguousarray(emb, dtype=np.float32).reshape(1, self.dim)
                _, ids = self.index.search(query, TOP_K)
                out = pb_utils.Tensor("NEIGHBOR_IDS", ids[0].astype(np.int64))
                responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
            except Exception as e:  # ошибка одного запроса не роняет модель
                responses.append(
                    pb_utils.InferenceResponse(
                        output_tensors=[], error=pb_utils.TritonError(str(e))
                    )
                )
        return responses

    def finalize(self):
        self.index = None
