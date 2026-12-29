# ch11/lab11_2_local_quant.py
"""Лаб 11.2. Qwen3-0.6B на Mac: fp32 / fp16 / bf16 на MPS, fp32 и динамический INT8 на CPU.
Меряем prefill (≈ TTFT), скорость декодирования (ток/с), размер весов и качество (slot F1 на 6 запросах)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import io
import json
import time
import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from bimai.infer.hf_local import HFLocalLLM
from bimai.nlp.llm_extract import build_messages, extract_llm
from bimai.nlp.metrics import load_requests, score

warnings.filterwarnings("ignore")
OUT = Path("runs/ch11")
OUT.mkdir(parents=True, exist_ok=True)
MID = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(MID)
rows = [r for r in load_requests("holdout") if r["in_scope"]][:6]
msgs = build_messages(rows[0]["text"], few_shot=True)
N_NEW = 64


def weights_mb(model) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / 1e6


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def speed(model, device: str, repeats: int = 3) -> tuple[float, float, list[int]]:
    """Лучшее из repeats прогонов: на общей машине минимум ближе всего к «чистому» времени."""
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                  return_dict=True, return_tensors="pt").to(device)
    kw = dict(do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
    prefills, totals = [], []
    with torch.inference_mode():
        model.generate(**enc, max_new_tokens=8, **kw)                       # прогрев
        for _ in range(repeats):
            sync(device); t0 = time.perf_counter()
            model(**enc)                                                    # prefill всего промпта
            sync(device); prefills.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            out = model.generate(**enc, max_new_tokens=N_NEW, min_new_tokens=N_NEW, **kw)
            sync(device); totals.append(time.perf_counter() - t0)
    prefill = min(prefills)
    decode_tps = (N_NEW - 1) / max(min(totals) - prefill, 1e-9)
    return prefill, decode_tps, out[0, enc["input_ids"].shape[1]:].tolist()


def variant(name: str):
    if name.startswith("mps"):
        dtype = {"mps-fp32": torch.float32, "mps-fp16": torch.float16, "mps-bf16": torch.bfloat16}[name]
        return AutoModelForCausalLM.from_pretrained(MID, dtype=dtype).to("mps").eval(), "mps"
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).eval()
    if name == "cpu-int8":
        from torch.ao.quantization import quantize_dynamic
        torch.backends.quantized.engine = "qnnpack"                         # ARM; на x86 — "x86"/"fbgemm"
        model = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    return model, "cpu"


prompt_text = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, tokenize=False)
n_prompt = len(tok(prompt_text)["input_ids"])
print(f"torch {torch.__version__}, промпт {n_prompt} токенов, генерируем {N_NEW}")
ref_ids, results = None, []
for name in ["mps-fp32", "mps-fp16", "mps-bf16", "cpu-fp32", "cpu-int8"]:
    model, device = variant(name)
    prefill, tps, ids = speed(model, device)
    ref_ids = ref_ids or ids
    same = next((i for i, (a, b) in enumerate(zip(ids, ref_ids)) if a != b), len(ids))
    llm = HFLocalLLM(model=model, tokenizer=tok)
    ex = [extract_llm(r["text"], llm, few_shot=True) for r in rows]
    f1 = score(rows, [e.slots for e in ex], [e.in_scope for e in ex]).micro()[2]
    res = {"variant": name, "weights_mb": weights_mb(model), "prefill_ms": prefill * 1000, "decode_tps": tps,
           "same_prefix": same, "slot_f1": f1, "valid_json": sum(e.valid_json for e in ex)}
    results.append(res)
    print(f"{name:9} веса {res['weights_mb']:7.0f} МБ | prefill {res['prefill_ms']:6.0f} мс | "
          f"декодирование {tps:5.1f} ток/с | совпадает с fp32: {same}/{N_NEW} токенов | "
          f"slot F1 {f1:.3f}, JSON {res['valid_json']}/6", flush=True)
    del model, llm
    if device == "mps":
        torch.mps.empty_cache()
print("\nответ fp32:", tok.decode(ref_ids)[:160])
(OUT / "local_quant.json").write_text(json.dumps(results, indent=1))
