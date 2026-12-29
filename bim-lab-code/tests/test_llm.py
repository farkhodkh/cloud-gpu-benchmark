"""Тесты единого клиента LLM (гл. 07) без сети и GPU: JSON-ремонт, structured, tool loop, форматы
OpenAI/Claude (через httpx.MockTransport — проверяем реальное тело запроса SDK), маршрутизатор."""
import json
import sys
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bimai.interfaces import LLMClient, LLMResult  # noqa: E402
from bimai.llm import (AnthropicClient, CostTracker, FakeLLM, LLMConfigError, OpenAICompatClient, Router,  # noqa: E402
                       _to_anthropic, extract_json, parse_qwen_tool_calls, structured, tool_loop)
from bimai.schemas import ProjectRequest  # noqa: E402


class Snow(BaseModel):
    district: str
    sg_kpa: float


def test_extract_json_variants():
    assert extract_json('<think>хм</think>```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Вот: {"a": [1, 2,], "b": None, "c": True} конец') == {"a": [1, 2], "b": None, "c": True}
    assert extract_json('{"a": {"b": "x}"}, "c": 1') == {"a": {"b": "x}"}, "c": 1}   # оборванный конец
    assert extract_json('{"s": "кавычка \\" внутри"}') == {"s": 'кавычка " внутри'}
    with pytest.raises(ValueError):
        extract_json("нет json")


def test_structured_repairs():
    llm = FakeLLM(['{"district": "IV"}', '{"district": "IV", "sg_kpa": 2.0}'])
    r = structured(llm, [{"role": "user", "content": "снег IV"}], Snow, retries=1)
    assert r.value == Snow(district="IV", sg_kpa=2.0) and r.attempts == 2
    assert r.valid_json_first and not r.valid_schema_first
    assert "sg_kpa" in llm.calls[1][-1]["content"]                 # ошибка валидации ушла модели
    assert "JSON Schema" in llm.calls[0][0]["content"]
    d = structured(FakeLLM(['{"floors": 9}']), [{"role": "user", "content": "x"}], ProjectRequest,
                   defaults={"raw_text": "дом"})
    assert d.value.raw_text == "дом" and d.value.floors == 9


def test_tool_loop_and_errors():
    class Args(BaseModel):
        city: str

    script = [LLMResult(text="", tool_calls=[{"id": "1", "name": "climate", "arguments": {"town": "Казань"}}]),
              LLMResult(text="", tool_calls=[{"id": "2", "function": {"name": "climate",
                                                                      "arguments": '{"city": "Казань"}'}}]),
              "Казань — IV снеговой район."]
    res = tool_loop(FakeLLM(script), [{"role": "user", "content": "?"}],
                    {"climate": (Args, lambda a: {"snow_district": "IV", "city": a.city})})
    assert res.finished and res.steps == 3 and res.answer.startswith("Казань")
    assert [c["ok"] for c in res.calls] == [False, True]
    assert res.messages[2]["role"] == "tool" and "ошибка аргументов" in res.messages[2]["content"]


def test_parse_qwen_tool_calls():
    text, calls = parse_qwen_tool_calls('Сейчас.\n<tool_call>\n{"name": "get_snow_load", "arguments": '
                                        '{"district": "IV"}}\n</tool_call>')
    assert text == "Сейчас." and calls[0]["name"] == "get_snow_load" and calls[0]["arguments"] == {"district": "IV"}


def test_to_anthropic_conversion():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}},
                {"id": "b", "type": "function", "function": {"name": "f", "arguments": '{"x": 2}'}}]},
            {"role": "tool", "tool_call_id": "a", "content": "1"}, {"role": "tool", "tool_call_id": "b", "content": "2"}]
    system, out = _to_anthropic(msgs)
    assert system == [{"type": "text", "text": "S", "cache_control": {"type": "ephemeral"}}]
    assert out[1]["content"][0] == {"type": "tool_use", "id": "a", "name": "f", "input": {"x": 1}}
    assert len(out) == 3 and [b["tool_use_id"] for b in out[2]["content"]] == ["a", "b"]   # одно user-сообщение


def test_anthropic_requires_credentials(monkeypatch):
    for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(LLMConfigError, match="ant auth login"):
        AnthropicClient()


def test_anthropic_request_shape_via_mock_transport():
    import anthropic
    import httpx2                       # anthropic SDK 2.x работает на httpx2 (форк httpx)

    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta", "")
        return httpx2.Response(200, json={
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": '{"district": "IV", "sg_kpa": 2.0}'}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 120, "output_tokens": 15}})

    client = anthropic.Anthropic(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    llm = AnthropicClient("claude-opus-5-5", client=client)
    assert isinstance(llm, LLMClient)
    res = llm.chat([{"role": "system", "content": "Ты помощник"}, {"role": "user", "content": "снег IV"}], schema=Snow)
    body = seen["body"]
    assert seen["url"].endswith("/v1/messages?beta=true") or "/v1/messages" in seen["url"]
    assert body["output_config"]["format"]["type"] == "json_schema" and body["output_config"]["effort"] == "low"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"} and "temperature" not in body
    assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in seen["beta"]
    assert res.parsed == Snow(district="IV", sg_kpa=2.0) and res.input_tokens == 120
    assert CostTracker().add(res) == pytest.approx(120 / 1e6 * 4 + 15 / 1e6 * 20)


def test_openai_compat_via_mock_transport():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "created": 0, "model": "qwen3",
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [{"id": "t1", "type": "function", "function": {
                    "name": "get_snow_load", "arguments": '{"district": "IV"}'}}]}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 9, "total_tokens": 59}})

    llm = OpenAICompatClient("qwen3", base_url="http://local.test/v1", structured_mode="vllm",
                             http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    tools = [{"type": "function", "function": {"name": "get_snow_load", "parameters": {"type": "object"}}}]
    res = llm.chat([{"role": "user", "content": "снег"}], tools=tools, schema=Snow)
    assert res.tool_calls == [{"id": "t1", "name": "get_snow_load", "arguments": {"district": "IV"}}]
    assert seen["body"]["structured_outputs"]["json"]["title"] == "Snow" and seen["body"]["tools"] == tools
    assert res.input_tokens == 50


def test_router_privacy_and_fallback():
    local = FakeLLM(["local"], model="local")

    class Broken:
        model = "claude-opus-5-5"

        def chat(self, *a, **k):
            raise LLMConfigError("нет ключа")

    r = Router(local, FakeLLM(["remote"], model="remote"))
    assert r.chat([{"role": "user", "content": "Договор № 15, конфиденциально"}], hard=True).text == "local"
    assert r.chat([{"role": "user", "content": "составь план"}], hard=True).text == "remote"
    assert r.chat([{"role": "user", "content": "короткий вопрос"}]).text == "local"
    rb = Router(local, Broken())
    assert rb.chat([{"role": "user", "content": "план"}], hard=True).text == "local"
    assert "откат" in rb.log[0]
