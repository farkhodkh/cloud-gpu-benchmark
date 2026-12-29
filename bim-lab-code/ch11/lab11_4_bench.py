# ch11/lab11_4_bench.py
"""Лаб 11.4. Методика замера сервера LLM: bench.py против локального OpenAI-совместимого mock-сервера.
(1) эмуляция continuous batching (как vLLM/TensorRT-LLM) — видно насыщение по max_num_seqs;
(2) настоящая Qwen3-0.6B без батчинга — видно, как растёт TTFT при одновременных запросах.
Те же команды bench.py работают против vLLM/trtllm-serve на GPU (ch11/nvidia/*.sh — не запускались)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json

from bimai.infer.bench import format_table, sweep
from bimai.infer.mock_server import FakeEngine, HFEngine, create_app, start_in_thread

OUT = Path("runs/ch11")
OUT.mkdir(parents=True, exist_ok=True)

print("(1) fake-движок: continuous batching, max_num_seqs=16, шаг = 15 мс + 0.8 мс × батч")
srv = start_in_thread(create_app(FakeEngine(max_num_seqs=16)), 8011)
fake = sweep("http://127.0.0.1:8011/v1", "mock", [1, 2, 4, 8, 16, 32, 64], n_requests=64, max_tokens=64)
srv.should_exit = True
print(format_table(fake))

print("\n(2) hf-движок: Qwen3-0.6B на MPS, один запрос за раз, max_tokens=48")
srv = start_in_thread(create_app(HFEngine()), 8012)
hf = sweep("http://127.0.0.1:8012/v1", "qwen3-0.6b", [1, 2, 4], n_requests=8, max_tokens=48)
srv.should_exit = True
print(format_table(hf))
(OUT / "bench.json").write_text(json.dumps({"fake": fake, "hf": hf}, indent=1))
