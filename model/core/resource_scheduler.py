"""统一 CPU/RAM 预算解析与受限任务调度。"""
from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Iterable

logger = logging.getLogger(__name__)
_priority_lock = threading.Lock()
_priority_set = False


def normalize_resource_mode(mode: str | None) -> str:
    value = (mode or "balanced").lower()
    if value == "low":
        value = "eco"
    if value not in {"eco", "balanced", "max"}:
        raise ValueError(f"未知资源模式: {mode}")
    return value


@dataclass(frozen=True)
class GlobalResourceBudget:
    resource_mode: str
    cpu_budget: int
    ram_budget_gb: float
    outer_workers: int
    inner_threads: int


def resolve_global_budget(resource_mode="balanced", cpu_budget=None, ram_budget_gb=18.0,
                          outer_workers=None, inner_threads=None) -> GlobalResourceBudget:
    mode = normalize_resource_mode(resource_mode)
    logical = os.cpu_count() or 1
    physical = max(1, logical // 2)
    cpu = min(logical, int(cpu_budget)) if cpu_budget is not None else (physical if mode == "eco" else logical)
    if outer_workers is None and inner_threads is None:
        outer = min(cpu, 1 if mode == "eco" else 4 if mode == "balanced" else cpu)
        inner = max(1, cpu // outer)
    elif outer_workers is None:
        inner = max(1, int(inner_threads))
        outer = max(1, cpu // inner)
    elif inner_threads is None:
        outer = max(1, int(outer_workers))
        inner = max(1, cpu // outer)
    else:
        outer, inner = max(1, int(outer_workers)), max(1, int(inner_threads))
        cpu = min(logical, max(cpu, outer * inner))
    return GlobalResourceBudget(mode, cpu, float(ram_budget_gb), outer, inner)


def set_process_priority_windows(low_priority: bool = True) -> None:
    """进程级优先级只尝试设置一次；非 Windows 平台自然跳过。"""
    global _priority_set
    with _priority_lock:
        if _priority_set:
            return
        _priority_set = True
        if os.name == "nt":
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                kernel32.GetCurrentProcess.restype = ctypes.c_void_p
                kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                kernel32.SetPriorityClass.restype = ctypes.c_int
                kernel32.SetPriorityClass(kernel32.GetCurrentProcess(),
                                          0x00004000 if low_priority else 0x00000020)
            except Exception:
                logger.warning("无法设置 Windows 进程优先级", exc_info=True)


def estimate_task_ram_mb(n_rows: int, n_cols: int, family: str) -> float:
    base = max(1, n_rows) * max(1, n_cols) * 4 / (1024 * 1024)
    factor = {"krr_nys": 12, "lgb_reg": 8, "lgb_cls": 8, "xgb_reg": 8}.get(family, 4)
    return max(1.0, base * factor)


@dataclass
class ScheduledTask:
    fn: Callable[[], Any]
    cpu_tokens: int = 1
    ram_mb: float = 1.0
    name: str = ""


def run_scheduled_tasks(tasks: Iterable[ScheduledTask], budget: GlobalResourceBudget) -> list[dict[str, Any]]:
    """按输入顺序提交任务，调度器在 CPU/RAM token 均可用时才启动工作。"""
    tasks = list(tasks)
    ram_limit = budget.ram_budget_gb * 1024
    for task in tasks:
        if task.cpu_tokens < 1 or task.cpu_tokens > budget.cpu_budget or task.ram_mb < 0 or task.ram_mb > ram_limit:
            raise ValueError("任务资源需求超出调度预算")
    condition = threading.Condition()
    active_cpu = active_ram = 0
    results: list[dict[str, Any] | None] = [None] * len(tasks)

    def run(index: int, task: ScheduledTask):
        nonlocal active_cpu, active_ram
        with condition:
            condition.wait_for(lambda: active_cpu + task.cpu_tokens <= budget.cpu_budget and
                               active_ram + task.ram_mb <= ram_limit)
            active_cpu += task.cpu_tokens
            active_ram += task.ram_mb
        start_wall, start_cpu = time.perf_counter(), time.thread_time()
        try:
            value = task.fn()
            results[index] = {"name": task.name, "result": value,
                              "wall_ms": (time.perf_counter() - start_wall) * 1000,
                              "cpu_ms": (time.thread_time() - start_cpu) * 1000}
        finally:
            with condition:
                active_cpu -= task.cpu_tokens
                active_ram -= task.ram_mb
                condition.notify_all()

    with ThreadPoolExecutor(max_workers=budget.outer_workers) as pool:
        futures = [pool.submit(run, i, task) for i, task in enumerate(tasks)]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return [item for item in results if item is not None]
