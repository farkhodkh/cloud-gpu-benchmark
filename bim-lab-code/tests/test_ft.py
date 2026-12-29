"""Тесты гл. 10: SFT-датасет, отсутствие утечки holdout, формат prompt/completion, конфиг LoRA."""
import json
import random

import pytest

from bimai.ft.dataset import (SYSTEM_FT, build_examples, check_leakage, synth_example, target_json,
                              to_prompt_completion)
from bimai.ft.train_lora import LORA_TARGETS, TrainCfg
from bimai.nlp.llm_extract import coerce_slots
from bimai.nlp.metrics import load_requests
from bimai.nlp.rules import SLOTS


def test_target_json_roundtrip():
    slots = {**dict.fromkeys(SLOTS), "floors": 9, "length_m": 36.0, "width_m": 13.5, "city": "Казань"}
    s = target_json(slots, True)
    obj = json.loads(s)
    assert list(obj) == ["in_scope", *SLOTS] and obj["length_m"] == 36 and obj["width_m"] == 13.5
    back, scope, errors = coerce_slots(obj)
    assert back == slots and scope and not errors


def test_synth_examples_are_consistent():
    rng = random.Random(1)
    for _ in range(300):
        text, slots, scope = synth_example(rng)
        assert text and set(slots) == set(SLOTS)
        if slots["length_m"]:
            assert slots["length_m"] >= slots["width_m"]
        if not scope:
            assert all(v is None for v in slots.values())


def test_build_examples_no_holdout_leak():
    ex = build_examples(n_synth=120, dev_copies=1, seed=3)
    assert len(ex) == 160 and sum(e["source"] == "dev" for e in ex) == 40
    hold = {r["text"] for r in load_requests("holdout")}
    assert not hold & {e["text"] for e in ex}
    assert check_leakage(["жилой дом 9 этажей казань"], ["Дом 9 этажей, Казань"], jaccard=0.5)


def test_prompt_completion_format():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except OSError:
        pytest.skip("нет токенизатора Qwen3-0.6B в кэше HF")
    rows = to_prompt_completion(build_examples(n_synth=5, dev_copies=1)[:3], tok)
    for r in rows:
        assert SYSTEM_FT in r["prompt"] and r["prompt"].endswith("</think>\n\n")   # enable_thinking=False
        assert r["completion"].endswith(tok.eos_token)
        json.loads(r["completion"].removesuffix(tok.eos_token))


def test_train_cfg_defaults():
    cfg = TrainCfg()
    assert cfg.alpha == 2 * cfg.r and not cfg.qlora
    assert set(LORA_TARGETS) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
