"""Оптимизация энкодеров NormaBIM (гл. 21): PyTorch → ONNX → ONNX Runtime → TensorRT → Triton (гл. 20).

Цели — не LLM, а маленькие энкодеры RAG-конвейера (гл. 04–06):
- cross-encoder реранкер `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` — самый медленный этап поиска;
- эмбеддер `intfloat/multilingual-e5-small` (ONNX-экспорт уже есть в bimai/infer/onnx_embed.py, гл. 11).

Модули:
    export.py   — экспорт реранкера в ONNX (dynamo=True, dynamic_shapes), проверка графа, сверка с PyTorch
    ort.py      — сессии ONNX Runtime: уровни оптимизации графа, потоки, провайдеры; OrtReranker
    quant.py    — INT8 в ONNX Runtime: динамическая и статическая (QDQ) с калибровкой по корпусу норм
    evalrank.py — качество реранкинга (MRR, recall@1) и согласие рангов с эталоном на retrieval_qa
    bench.py    — замеры задержки/пропускной способности, единый JSON-формат результата
    engine.py   — TensorRT 11.x: сборка engine из ONNX, профили форм, timing cache, исполнение (нужен GPU NVIDIA)
    report.py   — Benchmark Report: JSON-результаты любых бэкендов → markdown
"""
