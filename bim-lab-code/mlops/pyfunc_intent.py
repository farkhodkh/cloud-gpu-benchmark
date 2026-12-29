"""MLflow-модель «из кода» (models from code): классификатор намерений = ONNX + токенизатор, без PyTorch.

Этот файл MLflow копирует в артефакт модели и исполняет при mlflow.pyfunc.load_model(...). Поэтому он
самодостаточен: только numpy, pandas, onnxruntime, tokenizers — никаких импортов из bimai/mlops.
Почему не pickle (cloudpickle экземпляра класса): код модели виден, версионируется в git и не зависит от
того, как был устроен процесс, который её сохранил.

    m = mlflow.pyfunc.load_model("models:/normabim-intent-classifier@champion")
    m.predict(pd.DataFrame({"text": ["Что входит в раздел АР?"]}))   # → DataFrame intent, confidence
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from mlflow.models import set_model
from mlflow.pyfunc import PythonModel


class IntentOnnxModel(PythonModel):
    def load_context(self, context):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = Path(context.artifacts["bundle"])
        self.cfg = json.loads((d / "serving.json").read_text(encoding="utf-8"))
        tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        pad = tcfg.get("pad_token", "[PAD]")
        self.tok.enable_truncation(max_length=self.cfg["max_length"])
        self.tok.enable_padding(pad_id=self.tok.token_to_id(pad), pad_token=pad)
        self.sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
        self.labels = self.cfg["labels"]

    def logits(self, texts: list[str]) -> np.ndarray:
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        return self.sess.run([self.cfg["output"]], {"input_ids": ids, "attention_mask": mask})[0]

    def predict(self, context, model_input, params=None):
        if isinstance(model_input, pd.DataFrame):
            texts = model_input["text"].astype(str).tolist()
        else:
            texts = [str(t) for t in model_input]
        z = self.logits(texts)
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        return pd.DataFrame({"intent": [self.labels[i] for i in p.argmax(1)], "confidence": p.max(1).round(6)})


set_model(IntentOnnxModel())
