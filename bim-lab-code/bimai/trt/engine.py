"""TensorRT 11.x: сборка engine из ONNX и исполнение (гл. 21, лаба 21.3). НУЖЕН GPU NVIDIA.

Не запускался в курсе: нужен GPU NVIDIA. Код написан по документации TensorRT 11.5 (контейнер
nvcr.io/nvidia/tensorrt:26.11-py3) и проверяется на Mac только на импорт и разбор аргументов (tests/test_trt.py).

Главное отличие TensorRT 11 от 10: сети всегда строго типизированы (strongly typed). Флагов
BuilderFlag.FP16 / INT8 / FP8 и неявной INT8-калибровки (IInt8Calibrator) больше нет. Точность задаёт
сама ONNX-модель:
    FP32  — исходный reranker.fp32.onnx (TF32 для MatMul на Ampere+ включён по умолчанию);
    FP16  — ModelOpt AutoCast: python -m modelopt.onnx.autocast --onnx_path … (узлы → float16, опасные — FP32);
    INT8  — Q/DQ-модель: ModelOpt (quantize_mode="int8") или ORT quantize_static (лаба 21.2);
    FP8   — ModelOpt quantize_mode="fp8"; только compute capability ≥ 8.9 (Ada, Hopper, Blackwell).
В TensorRT 10.x те же модели тоже собираются (strongly typed — флаг сети), а флаги точности ещё работают —
см. legacy_precision ниже.

    eng = build_engine("runs/ch21/onnx/reranker.fp16.onnx", "runs/ch21/trt/reranker.fp16.plan",
                       profile=RERANK_PROFILE, timing_cache="runs/ch21/trt/timing.cache")
    run = TrtRunner("runs/ch21/trt/reranker.fp16.plan")
    logits = run(feeds)                                   # feeds: {"input_ids": int64 [B, S], ...}
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

# min / opt / max для каждого динамического входа. opt — форма, под которую builder подбирает тактики
# (самый частый случай в проде: 20 кандидатов реранкера, медианная длина пары ~128 токенов).
RERANK_PROFILE: dict[str, tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = {
    "input_ids": ((1, 8), (20, 128), (64, 512)),
    "attention_mask": ((1, 8), (20, 128), (64, 512)),
}
E5_PROFILE = {"input_ids": ((1, 8), (32, 128), (64, 512)), "attention_mask": ((1, 8), (32, 128), (64, 512))}


def trt_version() -> str | None:
    try:
        import tensorrt as trt

        return trt.__version__
    except ImportError:
        return None


def profile_to_trtexec(profile: dict[str, tuple]) -> list[str]:
    """Тот же профиль в виде флагов trtexec: --minShapes=input_ids:1x8,attention_mask:1x8 …"""
    out = []
    for flag, i in (("--minShapes", 0), ("--optShapes", 1), ("--maxShapes", 2)):
        out.append(flag + "=" + ",".join(f"{n}:{'x'.join(map(str, s[i]))}" for n, s in profile.items()))
    return out


def build_engine(onnx_path: str | Path, engine_path: str | Path, *, profile: dict[str, tuple] = RERANK_PROFILE,
                 timing_cache: str | Path | None = None, workspace_gb: float = 4.0, opt_level: int = 3,
                 legacy_precision: str | None = None, detailed_profile: bool = True,
                 verbose: bool = False) -> dict[str, Any]:
    """ONNX → сериализованный engine (.plan). Шаги: Builder → NetworkDefinition (пустая) → OnnxParser
    наполняет её слоями → BuilderConfig (память, профили, кэш тактик) → build_serialized_network.
    opt_level 0…5: сколько тактик перебирать (3 — по умолчанию; 5 — дольше сборка, иногда быстрее engine)."""
    import tensorrt as trt

    major = int(trt.__version__.split(".")[0])
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    if major == 10 and legacy_precision is None:
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)   # в 11.x — всегда так
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX-парсер TensorRT не принял модель:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    config.builder_optimization_level = opt_level
    if detailed_profile:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED     # имена и состав слитых слоёв в инспекторе
    if legacy_precision:                                                  # только TensorRT 10.x (weak typing)
        if major >= 11:
            raise ValueError("в TensorRT 11 флагов точности нет: подайте FP16/Q-DQ ONNX от ModelOpt")
        config.set_flag(getattr(trt.BuilderFlag, legacy_precision.upper()))

    prof = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        t = network.get_input(i)
        if t.name in profile:
            mn, opt, mx = profile[t.name]
            prof.set_shape(t.name, mn, opt, mx)
        elif -1 in tuple(t.shape):
            raise ValueError(f"динамический вход {t.name} без профиля форм")
    config.add_optimization_profile(prof)

    cache = None
    if timing_cache:                       # кэш замеров тактик: повторная сборка на том же GPU — в разы быстрее
        tc = Path(timing_cache)
        cache = config.create_timing_cache(tc.read_bytes() if tc.exists() else b"")
        config.set_timing_cache(cache, ignore_mismatch=False)

    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("сборка engine не удалась — запустите с verbose=True")
    build_s = time.perf_counter() - t0
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(plan))
    if cache is not None:
        Path(timing_cache).write_bytes(bytes(cache.serialize()))
    return {"engine": str(engine_path), "build_s": round(build_s, 1), "size_mb": engine_path.stat().st_size / 1e6,
            "trt": trt.__version__, "layers_in_network": network.num_layers}


def _check(res):
    """cuda.bindings возвращает (код ошибки, результат…) — проверяем код, отдаём результат."""
    from cuda.bindings import runtime as cudart

    err, *rest = res if isinstance(res, tuple) else (res,)
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA error: {err}")
    return rest[0] if len(rest) == 1 else rest


class TrtRunner:
    """Исполнение engine: Runtime → ICudaEngine → IExecutionContext. Буферы на GPU выделяются один раз
    под максимальную форму профиля; на каждый вызов — set_input_shape, копии H2D, execute_async_v3, D2H.
    Все операции ставятся в один CUDA stream (очередь команд GPU) и синхронизируются один раз в конце."""

    def __init__(self, engine_path: str | Path, profile: dict[str, tuple] = RERANK_PROFILE):
        import tensorrt as trt
        from cuda.bindings import runtime as cudart

        self.trt, self.cudart = trt, cudart
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = _check(cudart.cudaStreamCreate())
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in self.names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in self.names if n not in self.inputs]
        self.dtypes = {n: trt.nptype(self.engine.get_tensor_dtype(n)) for n in self.names}
        max_b, max_s = profile["input_ids"][2]
        self.dev: dict[str, int] = {}
        for n in self.names:
            shape = (max_b, max_s) if n in self.inputs else (max_b, 1)
            nbytes = int(np.prod(shape)) * np.dtype(self.dtypes[n]).itemsize
            self.dev[n] = _check(cudart.cudaMalloc(nbytes))
            self.context.set_tensor_address(n, int(self.dev[n]))

    @property
    def device_memory_mb(self) -> float:
        """Рабочая память контекста (активации), без весов."""
        return self.engine.device_memory_size_v2 / 1e6

    def __call__(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        cu = self.cudart
        hosts = {}
        for n in self.inputs:
            x = np.ascontiguousarray(feeds[n], dtype=self.dtypes[n])   # int64 → тип входа engine (обычно int64/int32)
            hosts[n] = x
            self.context.set_input_shape(n, x.shape)
            _check(cu.cudaMemcpyAsync(self.dev[n], x.ctypes.data, x.nbytes,
                                      cu.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        out_name = self.outputs[0]
        out = np.empty(tuple(self.context.get_tensor_shape(out_name)), dtype=self.dtypes[out_name])
        if not self.context.execute_async_v3(self.stream):
            raise RuntimeError("execute_async_v3 вернул False")
        _check(cu.cudaMemcpyAsync(out.ctypes.data, self.dev[out_name], out.nbytes,
                                  cu.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        _check(cu.cudaStreamSynchronize(self.stream))
        return out.astype(np.float32)

    def layer_info(self) -> list[dict]:
        """Слои engine после слияний (нужен profiling_verbosity=DETAILED при сборке)."""
        insp = self.engine.create_engine_inspector()
        info = json.loads(insp.get_engine_information(self.trt.LayerInformationFormat.JSON))
        return info.get("Layers", [])

    def close(self) -> None:
        for p in self.dev.values():
            self.cudart.cudaFree(p)
        self.cudart.cudaStreamDestroy(self.stream)
