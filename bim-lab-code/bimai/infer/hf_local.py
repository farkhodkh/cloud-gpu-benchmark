"""Локальная LLM через transformers, реализует протокол LLMClient (interfaces.py).

Назначение — лабы на ноутбуке без GPU NVIDIA: Qwen/Qwen3-0.6B на CPU или Apple MPS.
В продакшене тот же протокол реализует OpenAI-совместимый клиент к vLLM/TensorRT-LLM (гл. 07, 11).

    llm = HFLocalLLM()                                   # Qwen3-0.6B, устройство выбирается само
    r = llm.chat([{"role": "user", "content": "Привет"}], max_tokens=32)
    print(r.text, r.output_tokens, r.latency_s)

Особенности:
- шаблон чата применяется с enable_thinking=False: Qwen3 не пишет блок <think>, ответ сразу;
- temperature=0 → жадное декодирование (детерминированно, удобно для оценки);
- schema=PydanticModel → в system добавляется JSON Schema, ответ чинится и валидируется;
- adapter_path → поверх базы подключается LoRA-адаптер (гл. 10);
- stream() отдаёт текст по кусочкам (нужно mock-серверу гл. 11 для замера TTFT).
"""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from typing import Any

import torch
from pydantic import BaseModel, ValidationError

from bimai.interfaces import LLMResult

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def pick_device(device: str | None = None) -> str:
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_dtype(device: str) -> torch.dtype:
    # bf16 на CUDA (Ampere+); на MPS/CPU fp32 — самый надёжный вариант для 0.6B
    return torch.bfloat16 if device == "cuda" else torch.float32


class HFLocalLLM:
    def __init__(self, model_id: str = DEFAULT_MODEL, *, device: str | None = None,
                 dtype: torch.dtype | None = None, adapter_path: str | None = None,
                 model: Any = None, tokenizer: Any = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = pick_device(device)
        self.dtype = dtype or default_dtype(self.device)
        self.model = model_id if adapter_path is None else f"{model_id}+{adapter_path}"
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_id)
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=self.dtype)
            if adapter_path:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, adapter_path)
            model = model.to(self.device)
        self.hf_model = model.eval()

    # ------------------------------------------------------------------ helpers
    def _prompt_ids(self, messages: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt",
        )
        return {k: v.to(self.hf_model.device) for k, v in enc.items()}

    def _gen_kwargs(self, temperature: float, max_tokens: int) -> dict[str, Any]:
        kw: dict[str, Any] = {"max_new_tokens": max_tokens, "pad_token_id": self.tokenizer.eos_token_id}
        if temperature <= 0:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        else:
            kw.update(do_sample=True, temperature=temperature)
        return kw

    @staticmethod
    def _with_schema(messages: list[dict[str, Any]], schema: type[BaseModel]) -> list[dict[str, Any]]:
        hint = ("Ответь только JSON-объектом по этой JSON Schema, без пояснений:\n"
                + json.dumps(schema.model_json_schema(), ensure_ascii=False))
        msgs = [dict(m) for m in messages]
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] = msgs[0]["content"] + "\n\n" + hint
        else:
            msgs.insert(0, {"role": "system", "content": hint})
        return msgs

    # ------------------------------------------------------------------ LLMClient
    def chat(self, messages: list[dict[str, Any]], *, schema: type[BaseModel] | None = None,
             tools: list[dict[str, Any]] | None = None, temperature: float = 0.0,
             max_tokens: int = 1024) -> LLMResult:
        if tools:
            raise NotImplementedError("HFLocalLLM не поддерживает tool calling: используйте клиент гл. 07")
        if schema is not None:
            messages = self._with_schema(messages, schema)
        inputs = self._prompt_ids(messages)
        n_in = inputs["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.hf_model.generate(**inputs, **self._gen_kwargs(temperature, max_tokens))
        dt = time.perf_counter() - t0
        new = out[0, n_in:]
        text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
        parsed = None
        if schema is not None:
            from bimai.nlp.jsonrepair import loads_lenient
            try:
                parsed = schema.model_validate(loads_lenient(text))
            except (ValueError, ValidationError):
                parsed = None
        return LLMResult(text=text, parsed=parsed, input_tokens=n_in, output_tokens=int(new.shape[0]),
                         latency_s=dt, model=self.model)

    def stream(self, messages: list[dict[str, Any]], *, temperature: float = 0.0,
               max_tokens: int = 256) -> Iterator[str]:
        """Генерация с выдачей текста по мере готовности (TextIteratorStreamer + поток)."""
        from transformers import TextIteratorStreamer

        inputs = self._prompt_ids(messages)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kw = {**inputs, **self._gen_kwargs(temperature, max_tokens), "streamer": streamer}

        def run() -> None:
            with torch.inference_mode():
                self.hf_model.generate(**kw)

        th = threading.Thread(target=run, daemon=True)
        th.start()
        for piece in streamer:
            if piece:
                yield piece
        th.join()
