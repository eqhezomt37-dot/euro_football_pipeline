"""并发缓存与全局资源预算的契约测试。"""
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from model.core.cache_store import CacheStore, CheckpointStore, make_cache_key
from model.core.resource_scheduler import (
    ScheduledTask, normalize_resource_mode, resolve_global_budget, run_scheduled_tasks,
)


def test_cache_singleflight_computes_once_across_threads(tmp_path):
    store = CacheStore(tmp_path)
    calls = 0
    guard = threading.Lock()

    def compute():
        nonlocal calls
        with guard:
            calls += 1
        time.sleep(0.05)
        return {"value": 7}

    with ThreadPoolExecutor(max_workers=12) as pool:
        values = list(pool.map(lambda _: store.get_or_compute("node", {"x": 1}, compute), range(12)))
    assert calls == 1
    assert values == [{"value": 7}] * 12


def test_corrupt_manifest_falls_back_to_recompute(tmp_path):
    store = CacheStore(tmp_path)
    payload = {"a": 1}
    store.set("n", payload, 1)
    path = store._entry_path("n", make_cache_key("n", payload))
    path.with_suffix(".manifest.json").write_text("broken", encoding="utf-8")
    assert store.get_or_compute("n", payload, lambda: 2) == 2
    assert store.stats()["corrupt_fallbacks"] >= 1
    assert store.stats()["writes"] == 2


def test_stale_lock_recovers_and_compute_error_releases_lock(tmp_path):
    store = CacheStore(tmp_path)
    payload = {"key": "stale"}
    key = make_cache_key("n", payload)
    lock = store._entry_path("n", key).with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("dead", encoding="utf-8")
    old = time.time() - 600
    os.utime(lock, (old, old))
    with pytest.raises(RuntimeError):
        store.get_or_compute("n", payload, lambda: (_ for _ in ()).throw(RuntimeError("failed")))
    assert not lock.exists()
    assert store.get_or_compute("n", payload, lambda: "ok") == "ok"


def test_checkpoint_parallel_json_writes_have_unique_temps(tmp_path):
    store = CheckpointStore("parallel", tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: store.save_json("task", {"i": i}), range(24)))
    assert store.load_json("task") is not None
    assert not list(store.exp_dir.glob(".*.tmp"))


def test_checkpoint_retries_temporarily_busy_windows_files(tmp_path, monkeypatch):
    store = CheckpointStore("retry", tmp_path)
    replace = os.replace
    first_attempts = set()

    def replace_once_busy(source, target):
        if target not in first_attempts:
            first_attempts.add(target)
            err = PermissionError("模拟 Windows 暂时占用")
            err.winerror = 5
            raise err
        return replace(source, target)

    monkeypatch.setattr(os, "replace", replace_once_busy)
    store.save_json("task", {"i": 1})
    assert len(first_attempts) == 2
    assert store.load_json("task") == {"i": 1}
    assert not list(store.exp_dir.glob(".*.tmp"))


def test_resource_mode_and_scheduled_task_budgets():
    assert normalize_resource_mode("low") == "eco"
    with pytest.raises(ValueError):
        normalize_resource_mode("turbo")
    budget = resolve_global_budget("balanced", cpu_budget=2, ram_budget_gb=0.02,
                                   outer_workers=4, inner_threads=1)
    guard = threading.Lock()
    active = {"count": 0, "peak": 0}

    def task(value):
        with guard:
            active["count"] += 1
            active["peak"] = max(active["peak"], active["count"])
        time.sleep(0.02)
        with guard:
            active["count"] -= 1
        return value

    work = [ScheduledTask(lambda i=i: task(i), cpu_tokens=1, ram_mb=12) for i in range(8)]
    results = run_scheduled_tasks(work, budget)
    assert [item["result"] for item in results] == list(range(8))
    assert active["peak"] <= 1  # 20 MB RAM 预算下最多并行一个 12 MB 任务。
    assert all(item["wall_ms"] >= 0 and item["cpu_ms"] >= 0 for item in results)


def test_cache_store_l1_lru_eviction_no_unpack_error(tmp_path):
    """触及 L1 条数上限触发 LRU 淘汰时正常解包三元组且零写入错误。"""
    store = CacheStore(tmp_path / "lru_cache", enabled=True, memory_limit_mb=8, memory_limit_entries=2)
    for i in range(5):
        assert store.set("ns", {"k": i}, {"payload": [i] * 32}) is not None
    stats = store.stats()
    assert stats["write_errors"] == 0
    assert stats["l1_entries"] <= 2
    assert store.get("ns", {"k": 0}) == {"payload": [0] * 32}
