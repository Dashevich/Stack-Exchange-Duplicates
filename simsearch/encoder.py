"""Кодирование текста в эмбеддинг. Один и тот же код используется при сборке индекса и в клиенте."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import numpy as np

from . import config

_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[\W_]+", re.UNICODE)


def preprocess(text: str) -> str:
    """Предобработка перед моделью: Unicode NFC + схлопывание пробельных символов.

    Регистр и пунктуацию не трогаем: токенизатор all-MiniLM-L6-v2 сам приводит
    текст к нижнему регистру, а пунктуация несёт смысл ("C#" vs "C").
    """
    return _WS.sub(" ", unicodedata.normalize("NFC", text)).strip()


def dedup_key(text: str) -> str:
    """Ключ дедупликации каталога: casefold + не-буквенно-цифровые → пробел."""
    return _NON_ALNUM.sub(" ", text.casefold()).strip()


@lru_cache(maxsize=1)
def get_model():
    import torch
    from sentence_transformers import SentenceTransformer

    torch.manual_seed(0)
    model = SentenceTransformer(
        config.MODEL_NAME, revision=config.MODEL_REVISION, device="cpu"
    )
    model.eval()
    return model


def encode(texts: list[str], batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
    """Возвращает float32-матрицу [N, 384], строки нормированы к единичной длине (L2)."""
    model = get_model()
    emb = model.encode(
        [preprocess(t) for t in texts],
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,  # косинусная близость = скалярное произведение
        show_progress_bar=show_progress,
    )
    emb = np.ascontiguousarray(emb, dtype=np.float32)
    assert emb.shape[1] == config.EMBEDDING_DIM, emb.shape
    return emb


def encode_one(text: str) -> np.ndarray:
    return encode([text])[0]
