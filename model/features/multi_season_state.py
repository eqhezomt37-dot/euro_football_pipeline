"""阶段 3（前置 3）：零泄露滚动积分榜战意 + 跨季快慢变量分层状态空间。

核心原则：
  - 严格零泄露：第 i 场仅使用 kickoff_utc < target_kickoff 的历史完赛场次（同时间戳并发隔离）。
  - 缺失即 NaN + 掩码：PitchAPI stats/advanced 缺失严格置 NaN，不填假 0，保留 has_pitch_stats / has_pitch_adv。
  - 快变量（近 3/5 场）跨夏窗清零；慢变量（攻防强度）跨夏窗向联赛均值做贝叶斯收缩，前 4 轮平滑过渡。
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[2]
_CODE_DIR = str(_ROOT / "code")
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

from collections import defaultdict, deque
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from core.common import DB
from core.common import decode_json as _fast_loads
from core.common import text_id_batches as _id_batches
from core.settlement import effective_cards
from model.features.match_spine import open_readonly_db
from model.features.history_buffer import HistoryEventBuffer


def _py_mean(values) -> float:
    """小列表均值，空列表返回 NaN，避免 NumPy 空切片警告。"""
    return sum(values) / len(values) if values else float("nan")


def _safe_num(val) -> float:
    if val is None or val == "":
        return np.nan
    try:
        v = float(val)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _parse_fixtures_raw_stats(cur, fixture_ids: set[int]) -> dict[int, dict[str, float]]:
    """从 fixtures.raw_json 提取全/半场危险进攻。"""
    out: dict[int, dict[str, float]] = {}
    for ids in _id_batches(fixture_ids):
        marks = ",".join("?" for _ in ids)
        for fid, rj in cur.execute(f"SELECT fixture_id, raw_json FROM fixtures WHERE raw_json IS NOT NULL AND fixture_id IN ({marks})", ids):
            try:
                st = (_fast_loads(rj) or {}).get("statistics") or {}
            except (TypeError, ValueError):
                continue
            da = st.get("dangerous_attacks") or {}
            fh_da = (st.get("first_half") or {}).get("dangerous_attacks") or {}
            out[int(fid)] = {
                "home_da": _safe_num(da.get("home")),
                "away_da": _safe_num(da.get("away")),
                "home_fh_da": _safe_num(fh_da.get("home")),
                "away_fh_da": _safe_num(fh_da.get("away")),
            }
    return out


def _parse_pitch_metrics(cur, pitch_ids: set[str]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """合并读取 context_raw 与 pitch_raw 中的 PitchAPI stats（xG）与 advanced（PPDA）。"""
    stats_map: dict[str, dict[str, float]] = {}
    adv_map: dict[str, dict[str, float]] = {}

    def _extract_stats(payload_str: str) -> dict[str, float]:
        try:
            d = _fast_loads(payload_str)
        except (TypeError, ValueError):
            return {}
        inner = (d.get("raw") or {}).get("data") if isinstance(d.get("raw"), dict) else d
        if not isinstance(inner, dict):
            return {}
        # 明确固定 xG 类型优先级，避免 payload 中 item 的排列顺序覆盖目标字段。
        xg_priority = {"expected_goals_non_penalty": 3, "expected_goals": 2, "xg": 1}
        selected_priority = 0
        res = {"home_xg": np.nan, "away_xg": np.nan}
        for p in inner.get("periods") or []:
            if p.get("period") != "All":
                continue
            for g in p.get("groups") or []:
                for item in g.get("items") or g.get("stats") or []:
                    k = str(item.get("key") or item.get("name") or "").lower()
                    if xg_priority.get(k, 0) > selected_priority:
                        res["home_xg"] = _safe_num(item.get("home"))
                        res["away_xg"] = _safe_num(item.get("away"))
                        selected_priority = xg_priority[k]
        return res

    def _extract_adv(payload_str: str) -> dict[str, float]:
        try:
            d = _fast_loads(payload_str)
        except (TypeError, ValueError):
            return {}
        home_id = d.get("home_id")
        inner = (d.get("raw") or {}).get("data") if isinstance(d.get("raw"), dict) else d
        if not isinstance(inner, dict):
            return {}
        teams = inner.get("teams") or []
        if len(teams) != 2:
            return {}
        res = {"home_ppda": np.nan, "away_ppda": np.nan}
        for idx_t, t in enumerate(teams):
            tid = (t.get("team") or {}).get("id")
            ppda = _safe_num((t.get("defending") or {}).get("ppda"))
            if home_id:
                side = "home" if tid == home_id else "away"
            else:
                side = "home" if idx_t == 0 else "away"
            res[f"{side}_ppda"] = ppda
        return res

    for ids in _id_batches(pitch_ids):
        marks = ",".join("?" for _ in ids)
        for mid, kind, pstr in cur.execute(
            f"SELECT match_id, kind, payload FROM context_raw WHERE source='PitchAPI' AND kind IN ('stats', 'advanced') AND match_id IN ({marks})", ids
        ):
            if kind == "stats":
                stats_map[str(mid)] = _extract_stats(pstr)
            else:
                adv_map[str(mid)] = _extract_adv(pstr)

    has_pr = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pitch_raw'").fetchone()
    if has_pr:
        for ids in _id_batches(pitch_ids):
            marks = ",".join("?" for _ in ids)
            for pid, kind, pstr in cur.execute(
                f"SELECT pitch_id, kind, payload FROM pitch_raw WHERE kind IN ('stats', 'advanced') AND pitch_id IN ({marks})", ids
            ):
                if kind == "stats" and str(pid) not in stats_map:
                    stats_map[str(pid)] = _extract_stats(pstr)
                elif kind == "advanced" and str(pid) not in adv_map:
                    adv_map[str(pid)] = _extract_adv(pstr)

    return stats_map, adv_map


def _mean_or_nan(vals: list[float] | deque[float]) -> float:
    valid = [v for v in vals if v is not None and not np.isnan(v)]
    return float(_py_mean(valid)) if valid else np.nan


def build_multi_season_state(
    spine_df: pd.DataFrame,
    db_path: Path | str = DB,
    summer_shrink: float = 0.35,
    early_prior_k: float = 4.0,
    *,
    init_state: dict | None = None,
    return_state: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """基于对齐脊柱构建零泄露滚动积分榜战意与跨季快慢变量状态特征。"""
    if spine_df.empty:
        return (pd.DataFrame(), copy.deepcopy(init_state or {})) if return_state else pd.DataFrame()

    # 决策时间非单调时，必须先按真实可见水位排序，避免历史缓冲队列被高水位推进后
    # 再被较早的目标行读取。有效水位不会晚于本场开球。
    ordered = spine_df.copy()
    kickoff_ts = pd.to_datetime(ordered["kickoff_utc"], utc=True, errors="coerce")
    if "decision_as_of_utc" in ordered.columns:
        decision_ts = pd.to_datetime(ordered["decision_as_of_utc"], utc=True, errors="coerce")
        decision_ts = decision_ts.fillna(kickoff_ts)
        ordered["effective_as_of_utc"] = decision_ts.where(decision_ts <= kickoff_ts, kickoff_ts)
        ordered = ordered.sort_values(["effective_as_of_utc", "kickoff_utc", "fixture_id"], kind="stable")
    else:
        ordered["effective_as_of_utc"] = kickoff_ts
        ordered = ordered.sort_values(["kickoff_utc", "fixture_id"], kind="stable")
    ordered = ordered.reset_index(drop=True)
    fids = {int(x) for x in ordered["fixture_id"].tolist()}
    pids = {str(x) for x in ordered["pitch_id"].dropna().tolist() if str(x)}

    conn = open_readonly_db(db_path)
    try:
        cur = conn.cursor()
        raw_stats = _parse_fixtures_raw_stats(cur, fids)
        pitch_stats, pitch_adv = _parse_pitch_metrics(cur, pids)
    finally:
        conn.close()

    # 1. 战意积分榜状态: (league, season) -> team -> [pts, gd, gf, played]
    saved = copy.deepcopy(init_state or {})
    standings: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(dict, saved.get("standings", {}))

    # 2. 快变量窗口（跨夏窗清零）: (league, season, team) -> deque(maxlen=5)
    fast_saved = {
        key: defaultdict(lambda: deque(maxlen=5), {metric: deque(values, maxlen=5) for metric, values in metrics.items()})
        for key, metrics in saved.get("fast_hist", {}).items()
    }
    fast_hist: dict[tuple[str, str, str], dict[str, deque]] = defaultdict(
        lambda: defaultdict(lambda: deque(maxlen=5)), fast_saved
    )

    # 3. 慢变量全季状态 + 跨季先验
    slow_curr: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list), {k: defaultdict(list, v) for k, v in saved.get("slow_curr", {}).items()}
    )
    slow_prev_end: dict[tuple[str, str], dict[str, float]] = dict(saved.get("slow_prev_end", {}))
    lg_season_avg: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list), {k: defaultdict(list, v) for k, v in saved.get("lg_season_avg", {}).items()}
    )
    last_seen_season_by_lg: dict[str, str] = dict(saved.get("last_seen_season_by_lg", {}))

    out_rows: list[dict] = []
    history_buffer = HistoryEventBuffer()
    if saved.get("history_buffer"):
        history_buffer.restore_state(saved["history_buffer"])
    ranked_cache: dict[tuple[str, str], tuple[tuple, list, dict]] = {}

    def _flush(as_of=None, force: bool = False) -> None:
        # 比赛结束后的 150 分钟内仍视为未完成，隔离同日交叉开球和比赛延时。
        for event in history_buffer.drain_ready(as_of, force=force):
            u = event["payload"]
            lg, ssn, ht, at = u["league"], u["season"], u["norm_home"], u["norm_away"]
            # 更新积分榜
            st = standings[(lg, ssn)]
            for t in (ht, at):
                if t not in st:
                    st[t] = [0, 0, 0, 0]
            hg, ag = u["hg"], u["ag"]
            if hg is not None and ag is not None:
                hp = 3 if hg > ag else (1 if hg == ag else 0)
                ap = 3 if ag > hg else (1 if ag == hg else 0)
                st[ht][0] += hp
                st[ht][1] += hg - ag
                st[ht][2] += hg
                st[ht][3] += 1
                st[at][0] += ap
                st[at][1] += ag - hg
                st[at][2] += ag
                st[at][3] += 1

            # 更新快/慢变量
            for side, opp, tname in (("home", "away", ht), ("away", "home", at)):
                gf = u[f"{side}_gf"]
                ga = u[f"{opp}_gf"]
                da = u[f"{side}_da"]
                fh_da = u[f"{side}_fh_da"]
                ec = u[f"{side}_ec"]
                xg = u[f"{side}_xg"]
                xga = u[f"{opp}_xg"]
                ppda = u[f"{side}_ppda"]

                fh = fast_hist[(lg, ssn, tname)]
                for k_f, v_f in (("gf", gf), ("ga", ga), ("da", da), ("fh_da", fh_da), ("ec", ec), ("xg", xg), ("ppda", ppda)):
                    if not np.isnan(v_f):
                        fh[k_f].append(v_f)

                sc = slow_curr[(lg, ssn, tname)]
                for k_s, v_s in (("gf", gf), ("ga", ga), ("da", da), ("xg", xg), ("xga", xga)):
                    if not np.isnan(v_s):
                        sc[k_s].append(v_s)
                        lg_season_avg[(lg, ssn)][k_s].append(v_s)

    def _archive_season_if_needed(lg: str, ssn: str) -> None:
        prev_ssn = last_seen_season_by_lg.get(lg)
        if prev_ssn and prev_ssn != ssn:
            # 将上一赛季的球队慢变量均值归档为下一季先验（向联赛均值收缩）
            lg_means = {
                k: _mean_or_nan(vals)
                for k, vals in lg_season_avg.get((lg, prev_ssn), {}).items()
            }
            for (k_lg, k_ssn, k_team), metrics in slow_curr.items():
                if k_lg == lg and k_ssn == prev_ssn:
                    shrunk = {}
                    for m_name, vals in metrics.items():
                        t_avg = _mean_or_nan(vals)
                        l_avg = lg_means.get(m_name, np.nan)
                        if not np.isnan(t_avg) and not np.isnan(l_avg):
                            shrunk[m_name] = (1.0 - summer_shrink) * t_avg + summer_shrink * l_avg
                        elif not np.isnan(t_avg):
                            shrunk[m_name] = t_avg
                    if shrunk:
                        slow_prev_end[(lg, k_team)] = shrunk
        last_seen_season_by_lg[lg] = ssn

    for row in ordered.itertuples(index=False):
        k_utc = row.kickoff_utc
        # HistoryEventBuffer 只在该目标行的有效决策水位成熟结果。
        _flush(row.effective_as_of_utc)

        lg, ssn, ht, at = row.league, row.season, row.norm_home, row.norm_away
        _archive_season_if_needed(lg, ssn)

        # 1. 计算赛前滚动积分榜战意
        st = standings.get((lg, ssn), {})
        standing_key = (lg, ssn)
        standings_signature = tuple((t, *v) for t, v in sorted(st.items()))
        cached = ranked_cache.get(standing_key)
        if cached is None or cached[0] != standings_signature:
            ranked = sorted(st.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][2], kv[0]))
            rank_map = {t: i + 1 for i, (t, _) in enumerate(ranked)}
            ranked_cache[standing_key] = (standings_signature, ranked, rank_map)
        else:
            _, ranked, rank_map = cached
        n_teams = len(ranked)
        top_pts = ranked[0][1][0] if ranked else 0
        euro_idx = min(3, n_teams - 1) if n_teams > 0 else 0
        euro_pts = ranked[euro_idx][1][0] if ranked else 0
        rel_idx = max(0, n_teams - 3) if n_teams >= 4 else max(0, n_teams - 1)
        rel_pts = ranked[rel_idx][1][0] if ranked else 0

        h_pts = st.get(ht, [0, 0, 0, 0])[0]
        a_pts = st.get(at, [0, 0, 0, 0])[0]
        h_rank = rank_map.get(ht, np.nan)
        a_rank = rank_map.get(at, np.nan)

        # 2. 计算快变量（近3/5场，跨夏窗已天然清零）
        def _fast_feats(team_key: str, prefix: str) -> dict[str, float]:
            fh = fast_hist.get((lg, ssn, team_key), {})
            res = {}
            for k_f in ("gf", "ga", "da", "fh_da", "ec", "xg", "ppda"):
                dq = list(fh.get(k_f, ()))
                res[f"{prefix}_fast_r3_{k_f}"] = _mean_or_nan(dq[-3:])
                res[f"{prefix}_fast_r5_{k_f}"] = _mean_or_nan(dq[-5:])
            return res

        # 3. 计算慢变量（跨夏窗先验 + 前4轮平滑过渡）
        def _slow_feats(team_key: str, prefix: str) -> dict[str, float]:
            sc = slow_curr.get((lg, ssn, team_key), {})
            prior = slow_prev_end.get((lg, team_key), {})
            res = {}
            for k_s in ("gf", "ga", "da", "xg", "xga"):
                vals = sc.get(k_s, [])
                n_c = len(vals)
                curr_avg = _mean_or_nan(vals)
                p_val = prior.get(k_s, np.nan)
                if n_c == 0:
                    val = p_val
                elif np.isnan(p_val):
                    val = curr_avg
                else:
                    # 前4轮平滑过渡：w_curr = n_c / (n_c + early_prior_k)
                    w_c = n_c / (n_c + early_prior_k) if n_c < 4 else 1.0
                    val = w_c * curr_avg + (1.0 - w_c) * p_val
                res[f"{prefix}_slow_{k_s}"] = val
            return res

        rec = {
            "fixture_id": row.fixture_id,
            "league": lg,
            "season": ssn,
            "kickoff_utc": k_utc,
            "home_pts": h_pts,
            "away_pts": a_pts,
            "home_rank": h_rank,
            "away_rank": a_rank,
            "rank_diff": (h_rank - a_rank) if (not np.isnan(h_rank) and not np.isnan(a_rank)) else np.nan,
            "home_gap_top": h_pts - top_pts if ranked else 0,
            "away_gap_top": a_pts - top_pts if ranked else 0,
            "home_gap_euro": h_pts - euro_pts if ranked else 0,
            "away_gap_euro": a_pts - euro_pts if ranked else 0,
            "home_gap_rel": h_pts - rel_pts if ranked else 0,
            "away_gap_rel": a_pts - rel_pts if ranked else 0,
            "has_pitch_stats": bool(row.has_pitch_stats),
            "has_pitch_adv": bool(row.has_pitch_adv),
        }
        rec.update(_fast_feats(ht, "home"))
        rec.update(_fast_feats(at, "away"))
        rec.update(_slow_feats(ht, "home"))
        rec.update(_slow_feats(at, "away"))
        out_rows.append(rec)

        if row.status == "finished":
            fid = int(row.fixture_id)
            pid = str(row.pitch_id) if pd.notna(row.pitch_id) and row.pitch_id else ""
            rs = raw_stats.get(fid, {})
            ps = pitch_stats.get(pid, {}) if row.has_pitch_stats else {}
            pa = pitch_adv.get(pid, {}) if row.has_pitch_adv else {}
            hec = effective_cards(row.home_yellows, row.home_reds)
            aec = effective_cards(row.away_yellows, row.away_reds)
            history_buffer.push(
                int(row.fixture_id),
                k_utc,
                {
                    "kickoff_utc": k_utc,
                    "available_at": getattr(row, "available_at", None),
                    "actual_end_at": getattr(row, "actual_end_at", None),
                    "label_available_at": getattr(row, "label_available_at", None),
                    "league": lg,
                    "season": ssn,
                    "norm_home": ht,
                    "norm_away": at,
                    "hg": int(row.home_goals) if pd.notna(row.home_goals) else None,
                    "ag": int(row.away_goals) if pd.notna(row.away_goals) else None,
                    "home_gf": _safe_num(row.home_goals),
                    "away_gf": _safe_num(row.away_goals),
                    "home_da": rs.get("home_da", np.nan),
                    "away_da": rs.get("away_da", np.nan),
                    "home_fh_da": rs.get("home_fh_da", np.nan),
                    "away_fh_da": rs.get("away_fh_da", np.nan),
                    "home_ec": float(hec) if hec is not None else np.nan,
                    "away_ec": float(aec) if aec is not None else np.nan,
                    "home_xg": ps.get("home_xg", np.nan),
                    "away_xg": ps.get("away_xg", np.nan),
                    "home_ppda": pa.get("home_ppda", np.nan),
                    "away_ppda": pa.get("away_ppda", np.nan),
                },
            )

    result = pd.DataFrame(out_rows)
    if not return_state:
        return result
    state = {
        "standings": {k: {team: list(values) for team, values in table.items()} for k, table in standings.items()},
        "fast_hist": {k: {metric: list(values) for metric, values in hist.items()} for k, hist in fast_hist.items()},
        "slow_curr": {k: {metric: list(values) for metric, values in metrics.items()} for k, metrics in slow_curr.items()},
        "slow_prev_end": {k: dict(v) for k, v in slow_prev_end.items()},
        "lg_season_avg": {k: {metric: list(values) for metric, values in metrics.items()} for k, metrics in lg_season_avg.items()},
        "last_seen_season_by_lg": dict(last_seen_season_by_lg),
        "history_buffer": history_buffer.export_state(),
    }
    def _plain(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {_plain(k): _plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(_plain(v) for v in value)
        if isinstance(value, set):
            return {_plain(v) for v in value}
        return value
    return result, _plain(state)
