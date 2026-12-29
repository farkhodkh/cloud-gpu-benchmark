"""Единый клиент LLM (гл. 07). Все классы реализуют протокол `LLMClient` из interfaces.py:

    res = llm.chat(messages, schema=None, tools=None, temperature=0.0, max_tokens=1024) → LLMResult

Формат сообщений — OpenAI Chat Completions (lingua franca): {"role": "system"|"user"|"assistant"|"tool", ...};
у ассистента может быть "tool_calls" в формате OpenAI, у инструмента — "tool_call_id". Инструменты —
{"type": "function", "function": {"name", "description", "parameters": JSON Schema}}.
В LLMResult.tool_calls вызовы нормализованы: [{"id", "name", "arguments": dict}].

Реализации:
- OpenAICompatClient — любой сервер с /v1/chat/completions: vLLM, SGLang, TensorRT-LLM (trtllm-serve), Ollama,
  llama.cpp (llama-server), NVIDIA NIM, OpenAI; адрес — base_url;
- AnthropicClient   — Claude Messages API (anthropic SDK), ключ из ANTHROPIC_API_KEY;
- HFLocalClient     — transformers в процессе (база — bimai.infer.hf_local.HFLocalLLM, гл. 11) + tool calling Qwen3;
- FakeLLM           — детерминированный двойник для тестов (см. также bimai.agents.testing.ScriptedLLM);
- Router            — маршрутизация локально / API по чувствительности данных и сложности задачи.

Помощники: structured() — JSON по pydantic-схеме с извлечением, валидацией и повтором-ремонтом;
tool_loop() — простой цикл вызова инструментов; CostTracker — учёт токенов и стоимости.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Iterator

from pydantic import BaseModel, ValidationError

from .interfaces import LLMClient, LLMResult


class LLMConfigError(RuntimeError):
    """Клиент не настроен (нет ключа, пакета, сервера). Текст ошибки объясняет, что сделать."""


# ------------------------------------------------------------------ JSON из ответа модели

_THINK = re.compile(r"<think>.*?</think>", re.S)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _balanced(text: str, start: int) -> str:
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]                                   # оборванный ответ — попробуем починить ниже


def _close_brackets(s: str) -> str:
    """Дописывает недостающие кавычку и скобки оборванного JSON (скобки внутри строк не считаются)."""
    stack, in_str, esc = [], False, False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    s = s + '"' if in_str else s.rstrip().rstrip(",")
    return s + "".join(reversed(stack))


def extract_json(text: str) -> dict[str, Any]:
    """Достаёт первый JSON-объект: убирает <think>, ```json-обёртку, текст вокруг; чинит висячие запятые,
    Python-литералы и незакрытые скобки. Бросает ValueError, если объекта нет."""
    text = _THINK.sub("", text)
    if "<think>" in text:
        text = text.split("<think>")[0]
    if m := _FENCE.search(text):
        text = m.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("в ответе нет JSON-объекта")
    s = _balanced(text, start)
    for attempt in range(3):
        try:
            obj = json.loads(s)
            if not isinstance(obj, dict):
                raise ValueError("JSON — не объект")
            return obj
        except json.JSONDecodeError:
            if attempt == 0:
                s = re.sub(r",\s*([}\]])", r"\1", s)
                s = re.sub(r"\bNone\b", "null", re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", s)))
            elif attempt == 1:
                s = _close_brackets(s)
    raise ValueError("не удалось разобрать JSON")


def schema_instruction(schema: type[BaseModel]) -> str:
    return ("Ответь только одним JSON-объектом, который соответствует JSON Schema ниже. Без пояснений и markdown.\n"
            + json.dumps(schema.model_json_schema(), ensure_ascii=False))


@dataclass
class StructuredResult:
    value: BaseModel | None
    attempts: int
    valid_json_first: bool              # первый ответ — разбираемый JSON
    valid_schema_first: bool            # первый ответ прошёл pydantic без ремонта
    raw: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


def structured(llm: LLMClient, messages: list[dict[str, Any]], schema: type[BaseModel], *, retries: int = 1,
               native: bool = False, defaults: dict[str, Any] | None = None, max_tokens: int = 512,
               add_schema_hint: bool = True) -> StructuredResult:
    """Structured output для любой модели.

    1. схема в промпте (system) — работает везде; native=True дополнительно передаёт schema в клиент
       (OpenAI response_format / vLLM structured_outputs / Claude output_config — constrained decoding);
    2. извлечение JSON (extract_json) и валидация pydantic; defaults подмешиваются до валидации
       (например raw_text, который модели переписывать незачем);
    3. ошибка → ответ модели и текст ошибки возвращаются ей, ещё `retries` попыток (repair).
    """
    msgs = [dict(m) for m in messages]
    if add_schema_hint:
        hint = schema_instruction(schema)
        if msgs and msgs[0]["role"] == "system":
            msgs[0]["content"] = msgs[0]["content"] + "\n\n" + hint
        else:
            msgs.insert(0, {"role": "system", "content": hint})
    out = StructuredResult(None, 0, False, False)
    for attempt in range(retries + 1):
        res = llm.chat(msgs, schema=schema if native else None, temperature=0.0, max_tokens=max_tokens)
        out.attempts += 1
        out.raw.append(res.text)
        out.input_tokens += res.input_tokens
        out.output_tokens += res.output_tokens
        if native and isinstance(res.parsed, schema):
            out.value = res.parsed
            out.valid_json_first |= attempt == 0
            out.valid_schema_first |= attempt == 0
            return out
        try:
            obj = extract_json(res.text)
            if attempt == 0:
                out.valid_json_first = True
            out.value = schema.model_validate({**(defaults or {}), **obj})
            if attempt == 0:
                out.valid_schema_first = True
            return out
        except (ValueError, ValidationError) as e:
            err = str(e).splitlines()
            err_text = "; ".join(err[:6])
            out.errors.append(err_text)
            msgs = msgs + [{"role": "assistant", "content": res.text[:2000]},
                           {"role": "user", "content": f"Ответ не прошёл проверку: {err_text}\n"
                                                       "Исправь и верни только корректный JSON-объект."}]
    return out


# ------------------------------------------------------------------ инструменты


def tool_spec(name: str, description: str, args: type[BaseModel]) -> dict[str, Any]:
    """Описание инструмента в формате OpenAI: параметры — JSON Schema из pydantic-модели."""
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": args.model_json_schema()}}


def normalize_call(tc: dict[str, Any]) -> dict[str, Any]:
    """{"id","name","arguments":dict} из нормализованного или OpenAI-формата."""
    fn = tc.get("function") or tc
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            args = {"_raw": args}
    return {"id": tc.get("id") or f"call_{abs(hash(json.dumps(args, sort_keys=True, ensure_ascii=False))) % 10**8}",
            "name": fn.get("name", ""), "arguments": args}


def assistant_tool_message(res: LLMResult) -> dict[str, Any]:
    return {"role": "assistant", "content": res.text or "", "tool_calls": [
        {"id": c["id"], "type": "function",
         "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
        for c in (normalize_call(t) for t in res.tool_calls)]}


@dataclass
class ToolLoopResult:
    answer: str
    calls: list[dict[str, Any]]          # [{"name", "arguments", "ok", "output"}]
    messages: list[dict[str, Any]]
    steps: int
    finished: bool


def tool_loop(llm: LLMClient, messages: list[dict[str, Any]], tools: dict[str, tuple[type[BaseModel], Callable]],
              *, descriptions: dict[str, str] | None = None, max_steps: int = 4, max_tokens: int = 400) -> ToolLoopResult:
    """Цикл: модель → tool_calls → исполняем (аргументы валидирует pydantic) → результат обратно → … → текст.
    Ошибка инструмента или аргументов не роняет цикл: её текст уходит модели как результат вызова.
    Полноценный агентный цикл с журналом и human-in-the-loop — bimai.agents.loop (гл. 12)."""
    specs = [tool_spec(n, (descriptions or {}).get(n, n), m) for n, (m, _) in tools.items()]
    msgs = [dict(m) for m in messages]
    calls: list[dict[str, Any]] = []
    for step in range(1, max_steps + 1):
        res = llm.chat(msgs, tools=specs, temperature=0.0, max_tokens=max_tokens)
        if not res.tool_calls:
            msgs.append({"role": "assistant", "content": res.text})
            return ToolLoopResult(res.text, calls, msgs, step, True)
        msgs.append(assistant_tool_message(res))
        for tc in (normalize_call(t) for t in res.tool_calls):
            name, args = tc["name"], tc["arguments"]
            try:
                model, fn = tools[name]
                output, ok = fn(model.model_validate(args)), True
            except KeyError:
                output, ok = f"ошибка: инструмента {name!r} нет; доступны {sorted(tools)}", False
            except ValidationError as e:
                output, ok = f"ошибка аргументов: {str(e).splitlines()[:3]}", False
            except Exception as e:                       # noqa: BLE001 — инструмент не должен ронять цикл
                output, ok = f"ошибка инструмента: {e}", False
            text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
            calls.append({"name": name, "arguments": args, "ok": ok, "output": text})
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "name": name, "content": text})
    return ToolLoopResult("", calls, msgs, max_steps, False)


# ------------------------------------------------------------------ OpenAI-совместимый клиент


class OpenAICompatClient:
    """Клиент к /v1/chat/completions. Один код для vLLM, SGLang, trtllm-serve, Ollama, llama-server, NIM, OpenAI.

    structured_mode — как передавать schema:
      "prompt"          — схема только в промпте (structured() делает это сам), сервер ничего не знает;
      "response_format" — response_format={"type": "json_schema", ...} (OpenAI, vLLM, SGLang, Ollama, NIM);
      "vllm"            — extra_body={"structured_outputs": {"json": schema}} (vLLM ≥ 0.12).
    """

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, *,
                 timeout: float = 120.0, max_retries: int = 2, structured_mode: str = "response_format",
                 http_client: Any = None):
        from openai import OpenAI

        self.model = model
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        key = api_key or os.environ.get("OPENAI_API_KEY") or ("not-needed" if self.base_url else None)
        if key is None:
            raise LLMConfigError("OpenAI: задайте OPENAI_API_KEY или base_url локального сервера "
                                 "(например http://localhost:8000/v1 для vLLM)")
        # SDK сам повторяет запросы при 408/429/5xx и сетевых ошибках с экспоненциальной задержкой
        self.client = OpenAI(base_url=self.base_url, api_key=key, timeout=timeout, max_retries=max_retries,
                             http_client=http_client)
        self.structured_mode = structured_mode

    def _kwargs(self, messages, schema, tools, temperature, max_tokens) -> dict[str, Any]:
        kw: dict[str, Any] = dict(model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if tools:
            kw["tools"] = tools
        if schema is not None and self.structured_mode == "response_format":
            kw["response_format"] = {"type": "json_schema",
                                     "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}
        elif schema is not None and self.structured_mode == "vllm":
            kw["extra_body"] = {"structured_outputs": {"json": schema.model_json_schema()}}
        return kw

    def chat(self, messages: list[dict[str, Any]], *, schema: type[BaseModel] | None = None,
             tools: list[dict[str, Any]] | None = None, temperature: float = 0.0, max_tokens: int = 1024) -> LLMResult:
        import openai

        t0 = time.perf_counter()
        try:
            r = self.client.chat.completions.create(**self._kwargs(messages, schema, tools, temperature, max_tokens))
        except openai.APIConnectionError as e:
            raise LLMConfigError(f"нет соединения с {self.base_url or 'api.openai.com'}: запущен ли сервер?") from e
        except openai.AuthenticationError as e:
            raise LLMConfigError("неверный ключ API (OPENAI_API_KEY)") from e
        msg = r.choices[0].message
        text = msg.content or ""
        calls = [normalize_call({"id": tc.id, "function": {"name": tc.function.name,
                                                             "arguments": tc.function.arguments}})
                 for tc in (msg.tool_calls or [])]
        parsed = None
        if schema is not None and text:
            try:
                parsed = schema.model_validate(extract_json(text))
            except (ValueError, ValidationError):
                parsed = None
        u = r.usage
        return LLMResult(text=text, parsed=parsed, tool_calls=calls, input_tokens=u.prompt_tokens if u else 0,
                         output_tokens=u.completion_tokens if u else 0, latency_s=time.perf_counter() - t0,
                         model=r.model or self.model)

    def stream(self, messages: list[dict[str, Any]], *, temperature: float = 0.0, max_tokens: int = 512) -> Iterator[str]:
        """Потоковая выдача (SSE): текст приходит кусками — пользователь видит ответ раньше (TTFT)."""
        s = self.client.chat.completions.create(model=self.model, messages=messages, temperature=temperature,
                                                max_tokens=max_tokens, stream=True)
        for ev in s:
            if ev.choices and ev.choices[0].delta.content:
                yield ev.choices[0].delta.content


# ------------------------------------------------------------------ Claude (Anthropic Messages API)


def _to_anthropic(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """OpenAI-сообщения → (system-блоки, messages) Claude. Результаты инструментов идут в user-сообщение
    блоками tool_result; подряд идущие результаты собираются в ОДНО сообщение (так требует API)."""
    system: list[dict[str, Any]] = []
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            system.append({"type": "text", "text": m["content"]})
        elif role == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": str(m["content"])}
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                    and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif role == "assistant" and m.get("tool_calls"):
            blocks: list[dict[str, Any]] = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for tc in (normalize_call(t) for t in m["tool_calls"]):
                blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]})
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": role, "content": m["content"]})
    if system:
        system[-1]["cache_control"] = {"type": "ephemeral"}   # стабильный префикс → кэш промпта
    return system, out


class AnthropicClient:
    """Claude через официальный SDK `anthropic`.

    - ключ: ANTHROPIC_API_KEY (или вход `ant auth login`); без учётных данных — LLMConfigError, не трейсбек;
    - schema → output_config.format (JSON Schema, constrained decoding на стороне API);
    - tools → инструменты Claude (input_schema); tool_use-блоки нормализуются в LLMResult.tool_calls;
    - системный промпт помечается cache_control: при повторных запросах префикс читается из кэша;
    - effort ("low" … "max") управляет глубиной рассуждений; temperature этим моделям не передаётся;
    - fallbacks=True: при отказе (stop_reason="refusal") API сам повторит запрос на резервной модели.
    """

    FALLBACK_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5")

    def __init__(self, model: str = "claude-opus-5-5", *, api_key: str | None = None, effort: str = "low",
                 timeout: float = 120.0, max_retries: int = 2, fallbacks: bool = True, client: Any = None):
        try:
            import anthropic
        except ImportError as e:
            raise LLMConfigError("установите пакет anthropic") from e
        self.anthropic = anthropic
        self.model = model
        self.effort = effort
        self.fallbacks = fallbacks and model in self.FALLBACK_MODELS
        if client is None:
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            has_profile = bool(os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("ANTHROPIC_PROFILE"))
            if not key and not has_profile:
                raise LLMConfigError("Claude API: нет учётных данных. Выполните `ant auth login` или задайте "
                                     "ANTHROPIC_API_KEY. Документы заказчика при этом уйдут во внешний сервис — "
                                     "для конфиденциальных данных используйте локальную модель (Router).")
            client = anthropic.Anthropic(api_key=key, timeout=timeout, max_retries=max_retries) if key \
                else anthropic.Anthropic(timeout=timeout, max_retries=max_retries)
        self.client = client

    def chat(self, messages: list[dict[str, Any]], *, schema: type[BaseModel] | None = None,
             tools: list[dict[str, Any]] | None = None, temperature: float = 0.0, max_tokens: int = 1024) -> LLMResult:
        a = self.anthropic
        system, msgs = _to_anthropic(messages)
        output_config: dict[str, Any] = {"effort": self.effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": a.transform_schema(schema)}
        kw: dict[str, Any] = dict(model=self.model, max_tokens=max_tokens, messages=msgs, output_config=output_config)
        if system:
            kw["system"] = system
        if tools:
            kw["tools"] = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                            "input_schema": t["function"]["parameters"]} for t in tools]
        t0 = time.perf_counter()
        try:
            if self.fallbacks:
                r = self.client.beta.messages.create(**kw, betas=["server-side-fallback-2026-07-01"],
                                                     fallbacks="default")
            else:
                r = self.client.messages.create(**kw)
        except a.AuthenticationError as e:
            raise LLMConfigError("Claude API: ключ недействителен") from e
        except a.APIConnectionError as e:
            raise LLMConfigError("Claude API: нет соединения с api.anthropic.com") from e
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [{"id": b.id, "name": b.name, "arguments": dict(b.input)} for b in r.content if b.type == "tool_use"]
        if r.stop_reason == "refusal":
            text = text or "[отказ модели]"
        parsed = None
        if schema is not None and text:
            try:
                parsed = schema.model_validate_json(text)
            except ValidationError:
                parsed = None
        return LLMResult(text=text, parsed=parsed, tool_calls=calls, input_tokens=r.usage.input_tokens,
                         output_tokens=r.usage.output_tokens, latency_s=time.perf_counter() - t0, model=r.model)


# ------------------------------------------------------------------ локальная модель transformers

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Qwen3 (формат Hermes) пишет вызовы так: <tool_call>{"name": ..., "arguments": {...}}</tool_call>."""
    calls = []
    for i, raw in enumerate(_TOOL_CALL.findall(text)):
        try:
            obj = extract_json(raw)
        except ValueError:
            continue
        if "name" in obj:
            calls.append(normalize_call({"id": f"call_{i}", "name": obj["name"],
                                         "arguments": obj.get("arguments", obj.get("parameters", {}))}))
    return _TOOL_CALL.sub("", text).strip(), calls


def HFLocalClient(model_id: str = "Qwen/Qwen3-0.6B", *, constrained: bool = False, **kwargs: Any) -> LLMClient:
    """Qwen/Qwen3-0.6B (по умолчанию) через transformers. Загрузку модели, chat() и stream() даёт
    HFLocalLLM из гл. 11 (bimai/infer/hf_local.py); здесь добавлены:
    - tool calling: инструменты передаются в шаблон чата модели, вызовы разбираются из тегов <tool_call>;
    - constrained=True: chat(schema=...) декодирует с грамматикой JSON Schema (xgrammar) — модель физически
      не может выдать токен, нарушающий схему. torch импортируется только при вызове."""
    llm = _hf_class()(model_id, **kwargs)
    llm.constrained = constrained
    return llm


@lru_cache(maxsize=1)
def _hf_class():
    try:
        from .infer.hf_local import HFLocalLLM
    except ImportError as e:                                  # pragma: no cover
        raise LLMConfigError("нет bimai/infer/hf_local.py (гл. 11) или не установлен torch/transformers") from e

    class _HFLocalClient(HFLocalLLM):
        def chat(self, messages: list[dict[str, Any]], *, schema: type[BaseModel] | None = None,
                 tools: list[dict[str, Any]] | None = None, temperature: float = 0.0,
                 max_tokens: int = 1024) -> LLMResult:
            if schema is not None and not tools and getattr(self, "constrained", False):
                return self._constrained(messages, schema, max_tokens)
            if not tools:
                return super().chat(messages, schema=schema, temperature=temperature, max_tokens=max_tokens)
            import torch

            enc = self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                                     enable_thinking=False, return_dict=True, return_tensors="pt")
            enc = {k: v.to(self.hf_model.device) for k, v in enc.items()}
            n_in = enc["input_ids"].shape[1]
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.hf_model.generate(**enc, **self._gen_kwargs(temperature, max_tokens))
            new = out[0, n_in:]
            raw = self.tokenizer.decode(new, skip_special_tokens=True)
            text, calls = parse_qwen_tool_calls(_THINK.sub("", raw))
            return LLMResult(text=text, tool_calls=calls, input_tokens=n_in, output_tokens=int(new.shape[0]),
                             latency_s=time.perf_counter() - t0, model=self.model)

        def _constrained(self, messages: list[dict[str, Any]], schema: type[BaseModel], max_tokens: int) -> LLMResult:
            import torch
            import xgrammar as xgr                       # pip install xgrammar (тот же движок, что в vLLM/SGLang)

            if not hasattr(self, "_xgr_compiler"):
                info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=self.hf_model.config.vocab_size)
                self._xgr_compiler, self._xgr_cache = xgr.GrammarCompiler(info), {}
            if schema not in self._xgr_cache:
                self._xgr_cache[schema] = self._xgr_compiler.compile_json_schema(schema)
            enc = self._prompt_ids(messages)
            n_in = enc["input_ids"].shape[1]
            proc = xgr.contrib.hf.LogitsProcessor(self._xgr_cache[schema])   # одноразовый: новый на каждый запрос
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.hf_model.generate(**enc, **self._gen_kwargs(0.0, max_tokens), logits_processor=[proc])
            new = out[0, n_in:]
            text = self.tokenizer.decode(new, skip_special_tokens=True).strip()
            try:
                parsed = schema.model_validate_json(text)
            except ValidationError:
                parsed = None                            # бывает при обрыве по max_tokens или ограничениях вне схемы
            return LLMResult(text=text, parsed=parsed, input_tokens=n_in, output_tokens=int(new.shape[0]),
                             latency_s=time.perf_counter() - t0, model=self.model + " +xgrammar")

    _HFLocalClient.__name__ = "HFLocalClient"
    return _HFLocalClient


# ------------------------------------------------------------------ тестовый двойник


class FakeLLM:
    """Детерминированная «модель»: handler(messages, tools) → str | LLMResult, или список ответов по очереди.
    Нужна в тестах RAG, structured() и маршрутизатора: без GPU, сети и случайности."""

    def __init__(self, handler: Callable[..., str | LLMResult] | list[str | LLMResult], model: str = "fake-llm"):
        self.model = model
        self.handler = handler
        self.calls: list[list[dict[str, Any]]] = []
        self._i = 0

    def chat(self, messages: list[dict[str, Any]], *, schema: type[BaseModel] | None = None,
             tools: list[dict[str, Any]] | None = None, temperature: float = 0.0, max_tokens: int = 1024) -> LLMResult:
        self.calls.append([dict(m) for m in messages])
        if callable(self.handler):
            out = self.handler(messages, tools)
        else:
            out = self.handler[min(self._i, len(self.handler) - 1)]
            self._i += 1
        res = out if isinstance(out, LLMResult) else LLMResult(text=out)
        res.model = self.model
        res.input_tokens = res.input_tokens or sum(len(str(m.get("content", ""))) for m in messages) // 3
        res.output_tokens = res.output_tokens or len(res.text) // 3
        if schema is not None and res.parsed is None:
            try:
                res.parsed = schema.model_validate(extract_json(res.text))
            except (ValueError, ValidationError):
                pass
        return res


# ------------------------------------------------------------------ стоимость и маршрутизация

# $ за 1 млн токенов (вход, выход). Claude — публичные цены API на конец 2026 г.; локальная модель — 0
# (её стоимость — железо и электричество, считается отдельно). Проверяйте актуальные цены перед расчётом.
PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class CostTracker:
    rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, res: LLMResult, tag: str = "") -> float:
        pin, pout = PRICES_PER_MTOK.get(res.model, (0.0, 0.0))
        usd = res.input_tokens / 1e6 * pin + res.output_tokens / 1e6 * pout
        self.rows.append({"tag": tag, "model": res.model, "in": res.input_tokens, "out": res.output_tokens,
                          "usd": usd, "latency_s": res.latency_s})
        return usd

    def summary(self) -> dict[str, Any]:
        by: dict[str, dict[str, float]] = {}
        for r in self.rows:
            d = by.setdefault(r["model"], {"calls": 0, "in": 0, "out": 0, "usd": 0.0})
            d["calls"] += 1
            d["in"] += r["in"]
            d["out"] += r["out"]
            d["usd"] += r["usd"]
        return by


PRIVATE_MARKERS = re.compile(r"конфиденциальн|коммерческая тайна|паспорт|снилс|инн\s*\d|договор №|"
                             r"персональн\w+ данн", re.I)


class Router:
    """LLMClient, который выбирает исполнителя:
    - данные заказчика (sensitive=True или маркеры в тексте) → только локальная модель;
    - задача «hard» (план, длинный вывод, tool use) и есть remote → API; иначе локально;
    - ошибка конфигурации/сети API → откат на локальную модель (и запись в журнал).
    """

    def __init__(self, local: LLMClient, remote: LLMClient | None = None, *, tracker: CostTracker | None = None):
        self.local, self.remote = local, remote
        self.tracker = tracker or CostTracker()
        self.model = f"router({local.model}|{remote.model if remote else '-'})"
        self.log: list[str] = []

    def choose(self, messages: list[dict[str, Any]], *, sensitive: bool = False, hard: bool = False) -> LLMClient:
        text = " ".join(str(m.get("content", "")) for m in messages)
        if sensitive or PRIVATE_MARKERS.search(text):
            return self.local
        return self.remote if (hard and self.remote is not None) else self.local

    def chat(self, messages: list[dict[str, Any]], *, schema: type[BaseModel] | None = None,
             tools: list[dict[str, Any]] | None = None, temperature: float = 0.0, max_tokens: int = 1024,
             sensitive: bool = False, hard: bool | None = None) -> LLMResult:
        hard = bool(tools) if hard is None else hard
        target = self.choose(messages, sensitive=sensitive, hard=hard)
        try:
            res = target.chat(messages, schema=schema, tools=tools, temperature=temperature, max_tokens=max_tokens)
        except LLMConfigError as e:
            if target is self.local:
                raise
            self.log.append(f"{target.model} недоступна ({e}); откат на {self.local.model}")
            target = self.local
            res = target.chat(messages, schema=schema, tools=tools, temperature=temperature, max_tokens=max_tokens)
        self.log.append(f"→ {target.model}")
        self.tracker.add(res)
        return res
