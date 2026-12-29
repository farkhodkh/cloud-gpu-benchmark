"""Агенты проектирования NormaBIM (гл. 12): архитектор, конструктор, расчётчик, сметчик и оркестратор.

Без LLM всё работает детерминированно. С LLM (любой LLMClient из bimai.interfaces) агенты используют её
только для нечисловых решений: выбор варианта из перечня, порядок вызова инструментов, пояснения.
"""
from .architect import ArchitectAgent
from .calculators import EstimatorAgent, LoadsAgent
from .orchestrator import (Decision, Orchestrator, PipelineState, ScriptedApprover, StageFailed, auto_approve,
                           print_trace)
from .structural import StructuralAgent
from .testing import ScriptedLLM, tool_call

__all__ = ["ArchitectAgent", "StructuralAgent", "LoadsAgent", "EstimatorAgent", "Orchestrator", "PipelineState",
           "Decision", "ScriptedApprover", "StageFailed", "auto_approve", "print_trace", "ScriptedLLM", "tool_call"]
