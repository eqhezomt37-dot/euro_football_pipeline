"""零 AI 额度本机重型任务性能看门狗。

每 N 秒静默巡检目标进程树、物理内存/Swap 与日志更新时间：
- 正常完成退出码 0；
- 连续命中爆内存/换页、CPU 躺平假死或日志停滞任一红线时，立即打印现场快照并以退出码 2 唤醒主会话调参止损。
"""
import argparse
import sys
import time
from pathlib import Path
import psutil


def _find_targets(match_substr: str):
    """按命令行关键字查找所有匹配的 Python 工作进程（排除自身）。"""
    me = psutil.Process().pid
    procs = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        if p.pid == me:
            continue
        cmd = " ".join(p.info.get("cmdline") or [])
        if match_substr in cmd:
            procs.append(p)
    # 同时纳入这些父进程的子进程（如 ProcessPoolExecutor worker）
    seen = {p.pid: p for p in procs}
    for p in list(procs):
        try:
            for child in p.children(recursive=True):
                if child.pid != me:
                    seen[child.pid] = child
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return list(seen.values())


def _sample_tree_cpu(procs) -> tuple[float, float]:
    """采样目标进程树总 CPU 百分比（多核累加）与总 RSS（GB）。"""
    for p in procs:
        try:
            p.cpu_percent(interval=None)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    time.sleep(1.5)
    total_cpu = 0.0
    total_rss = 0.0
    for p in procs:
        try:
            total_cpu += p.cpu_percent(interval=None)
            total_rss += p.memory_info().rss / 1e9
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total_cpu, total_rss


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--match", required=True, help="目标主进程命令行关键字（用于定位进程树）")
    ap.add_argument("--log-file", default="", help="可选：目标任务日志路径，用于检测日志停滞")
    ap.add_argument("--poll-sec", type=int, default=15, help="巡检间隔秒数（默认 15s，连续 2 轮即 30s 极速唤醒）")
    ap.add_argument("--stall-sec", type=int, default=900, help="日志无更新停滞阈值秒数（默认 900s=15分钟）")
    ap.add_argument("--ram-limit", type=float, default=88.0, help="物理内存告警线百分比（默认 88%%）")
    ap.add_argument("--swap-ram-gate", type=float, default=78.0, help="配合 Swap>=95%% 触发换页告警的物理内存门槛")
    ap.add_argument("--min-cpu", type=float, default=15.0, help="进程树总 CPU 低于此值判为躺平（默认 15%%）")
    ap.add_argument("--max-sys-cpu", type=float, default=92.0, help="全机总 CPU 高于此值判为过载抢前台（默认 92%%）")
    ap.add_argument("--under-sys-cpu", type=float, default=45.0, help="全机 CPU 低于此值且内存充裕时提示算力吃不满（默认 45%%）")
    ap.add_argument("--under-ram-cap", type=float, default=60.0, help="触发吃不满提示的物理内存上限（默认 60%%）")
    ap.add_argument("--strikes", type=int, default=2, help="连续命中多少轮红线后立刻告警退出（默认 2 轮）")
    ap.add_argument("--under-strikes", type=int, default=4, help="连续命中多少轮吃不满后提示加速（默认 4 轮=1分钟）")
    args = ap.parse_args()

    log_path = Path(args.log_file) if args.log_file else None
    mem_strikes = 0
    cpu_strikes = 0
    high_cpu_strikes = 0
    under_strikes = 0
    print(
        f"[{time.strftime('%H:%M:%S')}] 启动双边黄金区间看门狗 | match={args.match} | "
        f"poll={args.poll_sec}s stall={args.stall_sec}s RAM<{args.ram_limit}% "
        f"SysCPU=[{args.under_sys_cpu:.0f}%..{args.max_sys_cpu:.0f}%] ProcCPU>={args.min_cpu:.0f}%",
        flush=True,
    )

    while True:
        procs = _find_targets(args.match)
        if not procs:
            print(f"[{time.strftime('%H:%M:%S')}] 目标进程树已全部退出，看门狗正常结束。", flush=True)
            sys.exit(0)

        psutil.cpu_percent(interval=None)
        cpu_sum, rss_gb = _sample_tree_cpu(procs)
        sys_cpu = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        reasons = []

        # 1. 过高红线：爆内存 / Swap 狂换页（防系统卡死）
        if vm.percent >= args.ram_limit or (vm.percent >= args.swap_ram_gate and sw.percent >= 95.0):
            mem_strikes += 1
        else:
            mem_strikes = 0
        if mem_strikes >= args.strikes:
            reasons.append(f"内存/换页告急(RAM={vm.percent:.1f}%, SWAP={sw.percent:.1f}%, 进程RSS={rss_gb:.2f}GB)")

        # 2. 过高红线：全机 CPU 过载抢前台
        if sys_cpu >= args.max_sys_cpu:
            high_cpu_strikes += 1
        else:
            high_cpu_strikes = 0
        if high_cpu_strikes >= args.strikes:
            reasons.append(f"全机CPU过载恐卡前台(SysCPU={sys_cpu:.1f}% >= {args.max_sys_cpu:.0f}%)")

        # 3. 过低红线：进程树 CPU 躺平（死锁 / 降频 / I/O 死等）
        if cpu_sum < args.min_cpu:
            cpu_strikes += 1
        else:
            cpu_strikes = 0
        if cpu_strikes >= args.strikes:
            reasons.append(f"工作进程疑似卡死/降频(进程数={len(procs)}, 总CPU={cpu_sum:.1f}% < {args.min_cpu}%)")

        # 4. 过低提示：全机 CPU 与内存都明显吃不满（有余量可继续加速）
        if sys_cpu < args.under_sys_cpu and vm.percent < args.under_ram_cap:
            under_strikes += 1
        else:
            under_strikes = 0
        if under_strikes >= args.under_strikes:
            reasons.append(f"算力吃不满可加速(SysCPU={sys_cpu:.1f}%<{args.under_sys_cpu:.0f}%, RAM={vm.percent:.1f}%<{args.under_ram_cap:.0f}%)")

        # 5. 日志停滞检测
        if log_path and log_path.exists():
            stall_age = time.time() - log_path.stat().st_mtime
            if stall_age >= args.stall_sec:
                reasons.append(f"日志已停滞 {stall_age:.0f}s (>= {args.stall_sec}s)")

        if reasons:
            print(
                f"[{time.strftime('%H:%M:%S')}] [WATCHDOG ALERT] {' | '.join(reasons)} | "
                f"procs={len(procs)} proc_cpu={cpu_sum:.1f}% sys_cpu={sys_cpu:.1f}% rss={rss_gb:.2f}GB "
                f"RAM={vm.percent:.1f}% SWAP={sw.percent:.1f}%",
                flush=True,
            )
            sys.exit(2)

        time.sleep(max(5, args.poll_sec - 2))


if __name__ == "__main__":
    main()
