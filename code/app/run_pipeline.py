"""按安全依赖波次并发跑完一轮数据更新，逐步汇总失败与依赖跳过情况。

上游步骤失败时跳过直接/间接依赖它的下游步骤，独立分支照常执行；
BetArchives 抓取和 The Odds API 不进自动化主链，这里只调用纯本地回填（--fill-only）。
"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Step:
    id: str
    label: str
    script: str
    extra: tuple = ()
    depends_on: tuple = ()


# 直接按安全依赖波次和并行分支组织步骤，显示编号运行时自动生成。
WAVES = (
    (
        (
            Step('sync_big5', '五大联赛原始数据采集', 'ingest/sync_big5.py'),
            Step('big5_report', '五大联赛三张主表导出', 'export/big5_report.py', depends_on=('sync_big5',)),
        ),
        (
            Step('sync_espn_context', 'ESPN 赛程与名单', 'ingest/sync_espn_context.py'),
        ),
    ),
    (
        (
            Step('sync_secondary', '次级联赛与荷甲赛果盘口', 'ingest/sync_secondary.py'),
            Step('sync_football_data_history', 'Football-Data 历史赛果与盘口', 'ingest/sync_football_data_history.py',
                 extra=('--current-only',), depends_on=('sync_secondary',)),
            Step('sync_betarchives', '回填 BetArchives 角球牌数盘口', 'ingest/sync_betarchives.py',
                 extra=('--fill-only',), depends_on=('sync_secondary',)),
        ),
        (
            Step('sync_pitch_fixtures_and_officials', 'PitchAPI 赛程、裁判与临场主帅', 'ingest/sync_pitch_fixtures_and_officials.py'),
        ),
    ),
    (
        (
            Step('sync_teams', '球队对照表与导出表球队 ID', 'ingest/sync_teams.py'),
        ),
    ),
    (
        (
            Step('sync_clubelo', 'ClubElo 俱乐部实时评分', 'ingest/sync_clubelo.py', extra=('--today',)),
        ),
        (
            Step('sync_eloratings', '国家队 Elo 实时评分', 'ingest/sync_eloratings.py', extra=('--years', '2026')),
        ),
    ),
    (
        (
            Step('sync_coaches_tm', 'Transfermarkt 主帅变动定点增量', 'ingest/sync_coaches_tm.py',
                 extra=('--sync-changes',)),
            Step('sync_absences_tm', 'Transfermarkt 12 联赛赛前伤停快照', 'ingest/sync_absences_tm.py'),
        ),
        (
            Step('sync_presnap', '赛前盘口与阵容快照', 'ingest/sync_presnap.py'),
        ),
    ),
    (
        (
            Step('export_context_features', '球员分钟、负荷、裁判与临场主帅记录', 'export/export_context_features.py',
                  depends_on=('sync_espn_context', 'sync_pitch_fixtures_and_officials')),
            Step('predictions_settle_v2', '结算 V2 实盘决策', 'app/predictions.py',
                 extra=('--settle-v2',), depends_on=('sync_big5',)),
            Step('sync_teams_names_only', '导出表队名中文化', 'ingest/sync_teams.py',
                 extra=('--names-only',)),
        ),
    ),
    (
        (
            Step('sync_odds_history_5dollar', '五大联赛 26/27 历史分钟级赔率增量补齐',
                 'ingest/sync_odds_history_5dollar.py',
                 extra=('--scope', 'big5', '--seasons', '26/27', '--workers', '3'),
                 depends_on=('sync_big5',)),
        ),
    ),
)

# 派生保留 STEPS（单测与文档契约只读使用，单一真源仍在 WAVES）。
STEPS = tuple((s.label, s.script, s.extra) for wave in WAVES for branch in wave for s in branch)
FULL_SUPPORTED = {'ingest/sync_big5.py', 'ingest/sync_espn_context.py', 'ingest/sync_pitch_fixtures_and_officials.py'}


def _build_cmd_extra(script, extra, full):
    """按 --full 模式生成传给子进程的附加参数。"""
    cmd_extra = list(extra)
    if full:
        if script in FULL_SUPPORTED and '--full' not in cmd_extra:
            cmd_extra.append('--full')
        elif script == 'ingest/sync_football_data_history.py':
            cmd_extra = [arg for arg in cmd_extra if arg != '--current-only'] + ['--full', '--no-cache-reuse']
    return cmd_extra


def _run_step(index, total, step, skipped, full, failed_steps, state_lock, print_lock):
    """执行单个子进程步骤；命中 --skip 或上游依赖失败时跳过。"""
    stem = Path(step.script).stem
    if stem in skipped or step.script.removesuffix('.py') in skipped or step.id in skipped:
        with print_lock:
            print(f'[{index}/{total}] 跳过 {step.label}', flush=True)
        return None

    with state_lock:
        failed_deps = [dep for dep in step.depends_on if dep in failed_steps]
        if failed_deps:
            failed_steps.add(step.id)
    if failed_deps:
        with print_lock:
            print(f'[{index}/{total}] 跳过 {step.label}（上游失败：{", ".join(failed_deps)}）', flush=True)
        return (step.label, 0.0, 'SKIP')

    cmd_extra = _build_cmd_extra(step.script, step.extra, full)
    with print_lock:
        print(f'[{index}/{total}] {step.label}', flush=True)
    step_start = time.monotonic()
    result = subprocess.run([sys.executable, '-B', str(CODE / step.script), *cmd_extra], cwd=ROOT)
    elapsed = time.monotonic() - step_start
    if result.returncode != 0:
        with state_lock:
            failed_steps.add(step.id)
    with print_lock:
        print(f'    [{index}/{total}] {step.label} 完成用时 {elapsed:.1f}s（退出码 {result.returncode}）', flush=True)
    return (step.label, elapsed, result.returncode)


def _run_branch(branch, total, skipped, full, failed_steps, state_lock, print_lock):
    """按顺序执行同波次内的一条串行分支。"""
    records = []
    for index, step in branch:
        rec = _run_step(index, total, step, skipped, full, failed_steps, state_lock, print_lock)
        if rec is not None:
            records.append(rec)
    return records


def _run_parallel_branches(branches, total, skipped, full, failed_steps, state_lock, print_lock):
    """使用 ThreadPoolExecutor 并发执行同波次互不依赖的子进程分支。"""
    if len(branches) == 1:
        return _run_branch(branches[0], total, skipped, full, failed_steps, state_lock, print_lock)
    records = []
    with ThreadPoolExecutor(max_workers=len(branches)) as pool:
        futures = [
            pool.submit(_run_branch, branch, total, skipped, full, failed_steps, state_lock, print_lock)
            for branch in branches
        ]
        for fut in futures:
            records.extend(fut.result())
    return records


def _numbered_waves(with_coaches_tm=False):
    """为 WAVES 中的步骤自动分配展示序号，按需追加全量主帅刷新。"""
    raw_waves = [[list(branch) for branch in wave] for wave in WAVES]
    if with_coaches_tm:
        raw_waves[-1][0].append(
            Step('sync_coaches_tm_refresh', 'Transfermarkt 12 联赛主帅履历', 'ingest/sync_coaches_tm.py',
                 extra=('--refresh',))
        )
    idx = 0
    numbered = []
    for wave in raw_waves:
        num_wave = []
        for branch in wave:
            num_branch = []
            for step in branch:
                idx += 1
                num_branch.append((idx, step))
            num_wave.append(num_branch)
        numbered.append(num_wave)
    return numbered, idx


def main():
    parser = argparse.ArgumentParser(description='按安全依赖波次并发跑完一轮数据更新')
    parser.add_argument('--skip', default='',
                        help='跳过的脚本名，逗号分隔，例如 sync_big5,sync_secondary')
    parser.add_argument('--full', action='store_true',
                        help='全量校准模式：扫全季赛程、重查已封存历史缺失项并重拉两赛季历史基座')
    parser.add_argument('--with-coaches-tm', action='store_true',
                        help='额外刷新 Transfermarkt 12 联赛主帅履历（耗时长，按需运行）')
    args = parser.parse_args()
    skipped = {name.strip() for name in args.skip.split(',') if name.strip()}
    waves, total = _numbered_waves(with_coaches_tm=args.with_coaches_tm)
    print_lock = threading.Lock()
    state_lock = threading.Lock()
    failed_steps = set()

    timings = []
    total_start = time.monotonic()
    for branches in waves:
        timings.extend(_run_parallel_branches(branches, total, skipped, args.full, failed_steps, state_lock, print_lock))

    failures = [f'{label}（退出码 {code}）' for label, _, code in timings if isinstance(code, int) and code != 0]
    skipped_deps = [label for label, _, code in timings if code == 'SKIP']
    total_elapsed = time.monotonic() - total_start
    print('---')
    print(f'总耗时 {total_elapsed:.1f}s：')
    for label, elapsed, code in timings:
        mark = 'SKIP' if code == 'SKIP' else ('OK' if code == 0 else f'ERR({code})')
        print(f'  {elapsed:6.1f}s  [{mark}] {label}')
    if skipped_deps:
        print(f'因上游失败跳过 {len(skipped_deps)} 个依赖步骤：{", ".join(skipped_deps)}')
    if failures:
        print(f'{len(failures)} 个步骤失败：')
        for failure in failures:
            print('  ', failure)
        return 1
    print('全部步骤完成。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
