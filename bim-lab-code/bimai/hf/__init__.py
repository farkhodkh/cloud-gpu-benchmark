"""Экосистема Hugging Face для NormaBIM (гл. 19): Hub, Datasets, Tokenizers, Trainer/Accelerate, карточки, ONNX.

Главный артефакт главы — классификатор намерений `runs/ch19/intent-classifier/` (HF-формат + safetensors).
Его читают гл. 20 (Triton), 21 (ONNX/TensorRT), 22 (MLOps) и Capstone (гл. 16) через `bimai.hf.infer`.
"""
from __future__ import annotations


from bimai import PKG_DIR

LAB_ROOT = PKG_DIR.parent                       # bim-lab-code
RUNS = LAB_ROOT / "runs" / "ch19"

# Базовая модель и ЗАКРЕПЛЁННАЯ ревизия (коммит на Hub). Ветка main может измениться — коммит нет.
BASE_MODEL = "cointegrated/rubert-tiny2"
BASE_REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"   # «add a vllm pointer», 2025-12-30
# Что скачиваем: только safetensors-веса, конфиг и токенизатор (без pytorch_model.bin и .pt — вдвое меньше и без pickle).
BASE_ALLOW = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "vocab.txt", "README.md"]

CLASSIFIER_DIR = RUNS / "intent-classifier"      # контракт для гл. 20–22 и Capstone
PREPARED_DIR = LAB_ROOT / "runs" / "ch17" / "prepared"
CH17_BASELINE_MACRO_F1 = 0.867                   # TF-IDF + LogReg, test (гл. 17, лаба 17.4)
SEED = 19


def quiet() -> None:
    """Убрать прогресс-бары и отчёты о загрузке из вывода лаб (в своих проектах их полезно видеть)."""
    import os
    import warnings

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    import datasets
    import transformers
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    datasets.disable_progress_bars()
    transformers.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
