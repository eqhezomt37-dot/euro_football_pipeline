"""V2 日常台账周报、漂移告警与部署回滚。"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Mapping

import pandas as pd

from model.features.match_spine import open_readonly_db
from model.registry import validate_model_id
from model.registry.deployment import rollback_deployment


def _metrics(rows: list[sqlite3.Row], lookback_days: int) -> dict:
    n = len(rows)
    units = [float(row['unit']) for row in rows]
    stakes = [float(row['stake_units'] if row['stake_units'] is not None else 1.0) for row in rows]
    pnl = [float(row['real_pnl_u']) * stake for row, stake in zip(rows, stakes)]
    positive = sum(value > 0 for value in units)
    pushes = sum(value == 0 for value in units)
    decided = n - pushes
    ordered = sorted(rows, key=lambda row: (row['kickoff_utc'] or '', row['match_id'] or ''))
    equity = peak = max_dd = 0.0
    streak = longest = 0
    for row in ordered:
        value = float(row['real_pnl_u']) * float(row['stake_units'] if row['stake_units'] is not None else 1.0)
        equity += value
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
        streak = streak + 1 if value < 0 else 0
        longest = max(longest, streak)
    days = {}
    for row in rows:
        day = (row['kickoff_utc'] or '')[:10]
        days[day] = days.get(day, 0.0) + float(row['real_pnl_u']) * float(row['stake_units'] if row['stake_units'] is not None else 1.0)
    active_days = len(days)
    return {
        'settled_bets': n,
        'unbeaten_pct': round(100 * sum(value >= 0 for value in units) / n, 2) if n else 0.0,
        'decisive_win_pct': round(100 * positive / decided, 2) if decided else 0.0,
        'any_profit_pct': round(100 * sum(value > 0 for value in pnl) / n, 2) if n else 0.0,
        'net_u': round(sum(pnl), 3),
        'flat_roi_pct': round(100 * sum(pnl) / sum(stakes), 2) if sum(stakes) else 0.0,
        'worst_day_u': round(min([0.0, *days.values()]), 3),
        'max_drawdown_u': round(max_dd, 3),
        'max_losing_streak': longest,
        'empty_day_pct': round(100 * max(0, lookback_days - active_days) / lookback_days, 2) if lookback_days else 0.0,
    }


def build_weekly_monitor_report(db_path: Path, deployment_path: Path, *, lookback_days: int = 30,
                                baseline_unb_pct: float = 63.12, max_dd_alert_u: float = 6.5,
                                max_streak_alert: int = 5) -> dict:
    """只以 official_pick 统计正式指标；watchlist 单独报告，不影响正式战绩。"""
    now = datetime.now(timezone.utc)
    cutoff = (now - timedelta(days=lookback_days)).date().isoformat()
    db_path = Path(db_path)
    if not db_path.is_file():
        raise FileNotFoundError(f'数据库文件不存在：{db_path}')
    conn = open_readonly_db(db_path)
    conn.row_factory = sqlite3.Row
    try:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_decisions'").fetchone()
        if exists is None:
            raise ValueError(f'数据库缺少 v2_decisions 表：{db_path}')
        rows = conn.execute('''SELECT d.role,d.decision_type,d.stake_units,d.run_date,d.match_id,d.pair_id,
            d.reason,s.unit,s.real_pnl_u,f.kickoff_utc
            FROM v2_decisions d LEFT JOIN v2_settlements s USING(decision_id)
            LEFT JOIN v2_forecasts f USING(forecast_id)
            WHERE COALESCE(d.run_date,'') >= ? AND COALESCE(d.run_date,'') <= ?''',
            (cutoff, now.date().isoformat())).fetchall()
        unsettled_rows = conn.execute('''SELECT f.kickoff_utc FROM v2_decisions d
            JOIN v2_forecasts f USING(forecast_id)
            LEFT JOIN v2_settlements s USING(decision_id)
            WHERE d.decision_type='official_pick' AND COALESCE(d.reason,'') != 'reference_pick'
              AND s.decision_id IS NULL
              AND f.kickoff_utc IS NOT NULL AND f.kickoff_utc <= ?
              AND COALESCE(d.run_date,'') >= ? AND COALESCE(d.run_date,'') <= ?
            ORDER BY f.kickoff_utc''',
            ((now - timedelta(minutes=150)).isoformat(), cutoff, now.date().isoformat())).fetchall()
        fixture_exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fixtures'").fetchone()
        latest_finished_fixture_utc = None
        if fixture_exists:
            try:
                fixture = conn.execute('''SELECT MAX(kickoff_utc) FROM fixtures
                    WHERE LOWER(COALESCE(status,'')) IN ('finished','complete','completed','ft','完赛')''').fetchone()
                latest_finished_fixture_utc = fixture[0] if fixture else None
            except sqlite3.OperationalError:
                # 兼容尚无标准 fixtures 字段的旧库，周报其他 V2 指标仍可生成。
                latest_finished_fixture_utc = None
    finally:
        conn.close()
    deployment = json.loads(Path(deployment_path).read_text(encoding='utf-8'))
    has_shadow = bool(deployment.get('shadow'))
    official = [
        row for row in rows
        if row['decision_type'] == 'official_pick'
        and row['reason'] != 'reference_pick'
        and row['unit'] is not None
    ]
    settled_count = len(official)
    unsettled_decisions = len(unsettled_rows)
    oldest_unsettled_kickoff = unsettled_rows[0]['kickoff_utc'] if unsettled_rows else None
    report = {
        'generated_at_utc': now.isoformat(), 'lookback_days': lookback_days,
        'baseline_unbeaten_pct': baseline_unb_pct,
        'settled_count': settled_count,
        'unsettled_decisions': unsettled_decisions,
        'oldest_unsettled_kickoff': oldest_unsettled_kickoff,
        'latest_finished_fixture_utc': latest_finished_fixture_utc,
        'active_models': {role: (deployment.get(role, {}).get('model_id') if isinstance(deployment.get(role), Mapping)
                                 else deployment.get(role)) for role in ('prod', 'shadow')},
        'prod': _metrics([row for row in official if row['role'] == 'prod'], lookback_days),
        'shadow': _metrics([row for row in official if row['role'] == 'shadow'], lookback_days) if has_shadow else None,
        'watchlist': {role: sum(row['role'] == role for row in rows if row['decision_type'] == 'watchlist_only')
                      for role in ('prod', 'shadow')},
        'alerts': [], 'health': 'GREEN',
    }
    alerts = report['alerts']
    if settled_count == 0:
        alerts.append({'level': 'YELLOW', 'role': 'prod', 'code': 'insufficient_data',
                       'message': '数据不足：统计窗口内没有已结算正式单，暂不能评为 GREEN。'})
    if unsettled_decisions:
        alerts.append({'level': 'YELLOW', 'role': 'official', 'code': 'unsettled_decisions',
                       'message': f'存在 {unsettled_decisions} 注正式决策超过开球 150 分钟仍未结算；最早开球 {oldest_unsettled_kickoff}；赛果水位 {latest_finished_fixture_utc or "暂无"}。'})
    for role in (('prod', 'shadow') if has_shadow else ('prod',)):
        metrics = report[role]
        if metrics['settled_bets'] >= 15 and metrics['unbeaten_pct'] < baseline_unb_pct - 8.0:
            alerts.append({'level': 'YELLOW', 'role': role, 'code': 'low_unbeaten_rate',
                           'message': f"{role} 近 {lookback_days} 天不败率 {metrics['unbeaten_pct']:.2f}% 低于告警线 {baseline_unb_pct - 8.0:.2f}%"})
        if metrics['max_drawdown_u'] > max_dd_alert_u:
            alerts.append({'level': 'RED', 'role': role, 'code': 'max_drawdown',
                           'message': f"{role} 最大回撤 {metrics['max_drawdown_u']:.3f}u 超过 {max_dd_alert_u:.3f}u"})
        if metrics['max_losing_streak'] > max_streak_alert:
            alerts.append({'level': 'RED', 'role': role, 'code': 'losing_streak',
                           'message': f"{role} 最大连黑 {metrics['max_losing_streak']} 注，超过 {max_streak_alert} 注"})
    prod, shadow = report['prod'], report['shadow']
    if shadow and prod['settled_bets'] >= 15 and shadow['settled_bets'] >= 15 and (
        shadow['unbeaten_pct'] - prod['unbeaten_pct'] >= 10 and shadow['net_u'] > prod['net_u']
    ):
        alerts.append({'level': 'YELLOW', 'role': 'shadow', 'code': 'shadow_outperforms_prod',
                       'message': 'shadow 不败率高于 prod 至少 10 个百分点且净收益更高，建议复核是否回滚。'})
    report['prod_vs_shadow'] = ({key: round(prod[key] - shadow[key], 3)
                                 for key in ('unbeaten_pct', 'decisive_win_pct', 'any_profit_pct', 'net_u',
                                             'flat_roi_pct', 'worst_day_u', 'max_drawdown_u', 'max_losing_streak')}
                                if shadow else None)
    levels = {alert['level'] for alert in alerts}
    report['health'] = 'INSUFFICIENT_DATA' if settled_count == 0 and 'RED' not in levels else 'RED' if 'RED' in levels else 'YELLOW' if levels else 'GREEN'
    report['rollback_command'] = (f'python -B -m model.pipelines.monitor_v2 --db "{db_path}" '
                                  f'--deployment-file "{deployment_path}" --rollback --reason "monitor_v2_alert"')
    return report


def render_weekly_monitor_md(report: Mapping) -> str:
    """将周报指标与告警渲染为便于值班阅读的 Markdown。"""
    lines = [f"# V2 日常监控周报：{report.get('health', 'YELLOW')}", '',
             f"统计窗口：近 {report.get('lookback_days', 30)} 天；生成时间：{report.get('generated_at_utc', '')}",
             f"正式单已结算：{report.get('settled_count', 0)} 注；超时未结：{report.get('unsettled_decisions', 0)} 注；"
             f"最早未结开球：{report.get('oldest_unsettled_kickoff') or '无'}；"
             f"赛果水位：{report.get('latest_finished_fixture_utc') or '暂无'}。", '',
             '| 角色 | 已结算 | 不败率 | 去走胜率 | 任何盈利 | 净收益 u | 平注 ROI | 单日最差 u | 最大回撤 u | 最大连黑 | 空仓日占比 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for role in ('prod', 'shadow'):
        if role == 'shadow' and report.get('active_models', {}).get('shadow') is None:
            lines.append('| shadow | 已下线（单轨模式） | — | — | — | — | — | — | — | — | — |')
            continue
        m = report.get(role, {})
        lines.append(f"| {role} | {m.get('settled_bets', 0)} | {m.get('unbeaten_pct', 0):.2f}% | {m.get('decisive_win_pct', 0):.2f}% | {m.get('any_profit_pct', 0):.2f}% | {m.get('net_u', 0):.3f} | {m.get('flat_roi_pct', 0):.2f}% | {m.get('worst_day_u', 0):.3f} | {m.get('max_drawdown_u', 0):.3f} | {m.get('max_losing_streak', 0)} | {m.get('empty_day_pct', 0):.2f}% |")
    watch = report.get('watchlist', {})
    shadow_watch = watch.get('shadow', 0) if report.get('active_models', {}).get('shadow') else '已下线（单轨模式）'
    lines.extend(['', f"观察单（不计入正式战绩）：prod {watch.get('prod', 0)} 注；shadow {shadow_watch} 注。", '', '## 告警'])
    alerts = report.get('alerts', [])
    lines.extend([f"- **{item['level']} · {item['role']}**：{item['message']}" for item in alerts] or ['- 无'])
    lines.extend(['', '## 回滚指引', '', f"`{report.get('rollback_command', '')}`", ''])
    return '\n'.join(lines)


def _health_check(db_path: Path, shadow_path: Path | None = None) -> dict:
    """检查 V2 四表台账与影子 CSV；不读取已废弃的 V1 predictions 表。"""
    db = Path(db_path)
    real_rows = 0
    settled_rows = 0
    if db.is_file():
        conn = open_readonly_db(db)
        try:
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_decisions'").fetchone()
            if exists:
                real_rows = conn.execute('SELECT COUNT(*) FROM v2_decisions WHERE role="prod"').fetchone()[0]
                settled_exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='v2_settlements'").fetchone()
                if settled_exists:
                    settled_rows = conn.execute('''SELECT COUNT(*) FROM v2_decisions d
                        JOIN v2_settlements s USING(decision_id) WHERE d.role='prod' ''').fetchone()[0]
        finally:
            conn.close()
    shadow_rows = 0
    max_missing_ratio = 0.0
    if shadow_path is not None and Path(shadow_path).is_file():
        sdf = pd.read_csv(Path(shadow_path))
        shadow_rows = len(sdf)
        if shadow_rows > 0:
            feat_cols = [c for c in sdf.columns if c != 'score']
            if feat_cols:
                max_missing_ratio = float(sdf[feat_cols].isna().mean().max())
    miss_alert = max_missing_ratio >= 0.20
    lights = {
        'v2_settlements': {'status': '数据不足' if settled_rows == 0 else '正常', 'value': settled_rows},
        'feature_missing_spike': {'status': '告警' if miss_alert else '正常', 'value': max_missing_ratio},
    }
    return {
        'ok': settled_rows > 0 and not miss_alert,
        'real_account': {'rows': real_rows, 'settled_rows': settled_rows, 'source': 'V2 四表'},
        'shadow_account': {'rows': shadow_rows, 'written_to_predictions': False},
        'lights': lights,
    }


def main() -> int:
    default_db = Path(__file__).resolve().parents[2] / 'data' / 'europe_football.sqlite3'
    parser = argparse.ArgumentParser(description='生成 V2 周报或回滚生产部署指针')
    parser.add_argument('--db', type=Path, default=default_db)
    parser.add_argument('--shadow', type=Path, default=None)
    parser.add_argument('--out-dir', type=Path, default=Path('output/v2_monitor'))
    parser.add_argument('--deployment-file', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'registry' / 'deployments' / 'active.json')
    parser.add_argument('--lookback-days', type=int, default=30)
    parser.add_argument('--check', action='store_true', help='执行部署或账号只读健康检查并退出')
    parser.add_argument('--json', action='store_true', help='以 JSON 输出健康检查结果')
    parser.add_argument('--rollback', action='store_true')
    parser.add_argument('--reason', default='manual_rollback')
    args = parser.parse_args()
    if args.check:
        if args.shadow is not None:
            report = _health_check(args.db, args.shadow)
            print(json.dumps(report, ensure_ascii=False))
            return 0 if report['ok'] else 1
        active = json.loads(Path(args.deployment_file).read_text(encoding='utf-8-sig'))
        for key in ('prod', 'prod_live', 'shadow'):
            if active.get(key):
                validate_model_id(active[key])
        payload = {'ok': True, 'prod': active.get('prod'), 'shadow': active.get('shadow'),
                   'default_track': active.get('default_track', 'early')}
        if active.get('prod_live'):
            payload['prod_live'] = active.get('prod_live')
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    if args.rollback:
        print(json.dumps(rollback_deployment(args.deployment_file, reason=args.reason), ensure_ascii=False, indent=2))
        return 0
    try:
        report = build_weekly_monitor_report(args.db, args.deployment_file, lookback_days=args.lookback_days)
    except (FileNotFoundError, ValueError) as exc:
        print(f'无法生成 V2 周报：{exc}')
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'weekly_monitor.md').write_text(render_weekly_monitor_md(report), encoding='utf-8')
    (args.out_dir / 'weekly_monitor.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"V2 周报已生成：{args.out_dir / 'weekly_monitor.md'} [{report['health']}]")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
