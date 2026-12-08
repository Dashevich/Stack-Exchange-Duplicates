import sys
from pathlib import Path

# torch должен загрузиться раньше faiss: иначе на Windows конфликтуют две
# OpenMP-библиотеки и кодирование замедляется в десятки раз.
import torch  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
