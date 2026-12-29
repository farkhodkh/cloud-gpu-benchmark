"""Triton Python backend: токенизатор HF (библиотека tokenizers) для реранкера и эмбеддера NormaBIM (гл. 20).

Один и тот же файл лежит в tokenizer_rerank/1 и tokenizer_e5/1; поведение задают parameters в config.pbtxt:
    MODE    pair | single   — пары (вопрос, пункт) для cross-encoder или одиночные тексты для e5
    MAX_LEN 512             — обрезка (у пар обрезается только второй текст — пункт нормы)
    PAD_TO  0 | N           — 0: паддинг до самой длинной последовательности в ЗАПРОСЕ;
                              N: фиксированная длина N — тогда запросы разных клиентов имеют одинаковую форму
                              и динамический батчер следующей модели может склеить их в один батч.
Файл tokenizer.json кладёт рядом скрипт python -m bimai.trt.triton_repo (он же копирует ONNX-модели).

Python backend: Triton запускает отдельный процесс-заглушку (stub) с этим кодом и общается с ним через
общую память. execute() получает СПИСОК запросов (их собрал динамический батчер) и обязан вернуть
столько же ответов в том же порядке.
"""
import json
import os

import numpy as np
import triton_python_backend_utils as pb_utils
from tokenizers import Tokenizer


class TritonPythonModel:
    def initialize(self, args):
        cfg = json.loads(args["model_config"])
        p = {k: v["string_value"] for k, v in cfg.get("parameters", {}).items()}
        self.mode = p.get("MODE", "pair")
        self.max_len = int(p.get("MAX_LEN", "512"))
        self.pad_to = int(p.get("PAD_TO", "0"))
        path = os.path.join(args["model_repository"], args["model_version"], "tokenizer.json")
        self.tok = Tokenizer.from_file(path)
        # XLM-R: <pad> = 1; обрезка — только второго текста пары (вопрос сохраняем целиком)
        self.tok.enable_truncation(max_length=self.max_len,
                                   strategy="only_second" if self.mode == "pair" else "longest_first")
        pad_id = self.tok.token_to_id("<pad>")
        if self.pad_to:
            self.tok.enable_padding(pad_id=pad_id, pad_token="<pad>", length=self.pad_to)
        else:
            self.tok.enable_padding(pad_id=pad_id, pad_token="<pad>")
        self.inputs = ["QUERY", "DOC"] if self.mode == "pair" else ["TEXT"]

    @staticmethod
    def _strings(request, name):
        arr = pb_utils.get_input_tensor_by_name(request, name).as_numpy()      # object-массив bytes, форма [B, 1]
        return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in arr.reshape(-1)]

    def execute(self, requests):
        responses = []
        for req in requests:
            try:
                if self.mode == "pair":
                    q, d = self._strings(req, "QUERY"), self._strings(req, "DOC")
                    # при max_batch_size > 0 у всех входов общая ось батча: клиент повторяет вопрос B раз
                    enc = self.tok.encode_batch(list(zip(q, d)))
                else:
                    enc = self.tok.encode_batch(self._strings(req, "TEXT"))
                ids = np.array([e.ids for e in enc], dtype=np.int64)
                mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
                responses.append(pb_utils.InferenceResponse(output_tensors=[
                    pb_utils.Tensor("input_ids", ids), pb_utils.Tensor("attention_mask", mask)]))
            except Exception as e:                           # noqa: BLE001 — ошибка одного запроса не роняет батч
                responses.append(pb_utils.InferenceResponse(error=pb_utils.TritonError(f"tokenizer: {e}")))
        return responses

    def finalize(self):
        self.tok = None
