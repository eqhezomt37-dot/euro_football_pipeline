"""五大联赛 5 季模型 v2 零泄露统一底表构建器。

复用底座：
  - match_spine.build_match_spine（统一对齐脊柱）
  - context_align.compute_match_referee_features & align_tm_espn_players（裁判多周期 + player_links）
  - multi_season_state.build_multi_season_state（跨季快慢变量 + 战意积分榜）
  - water_lines（去水等效盘口线、双泊松反解单队档位/理论港水、半场主让角*、退 0.25 档估算）

严格零泄露约定：
  - 全程按 (kickoff_utc, fixture_id) 升序推进，同时间戳缓冲 flush；
  - 仅用 opening 跨庄分歧与赛前已知数据，绝不偷看收盘变盘或未来赛果；
  - 临场首发/阵型特征全部加 live_ 前缀，与纯早盘特征物理隔离。
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[2]
_ROOT_STR = str(_ROOT)
if _ROOT_STR not in _sys.path:
    _sys.path.insert(0, _ROOT_STR)
_CODE_DIR = str(_ROOT / "code")
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
from collections import defaultdict, deque
from contextlib import closing
import csv
import copy
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import time
from typing import Mapping

import joblib
import numpy as np
import pandas as pd

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

from core.common import BIG5_LEAGUES, DB, FIVEDOLLAR_LEAGUES, normalize_season
from core.settlement import REV_OUTCOME, SCORE_UNIT, effective_cards, settle, settle_theoretical
from core.team_lookup import loose_key, translate_name
from model.features.context_align import (
    align_tm_espn_players,
    compute_absence_decay,
    compute_match_referee_features,
)
from model.features.match_spine import build_match_spine, open_readonly_db
from model.features.multi_season_state import build_multi_season_state
from model.features.history_buffer import HistoryEventBuffer, compute_ready_at
from model.features.water_lines import (
    DEFAULT_WATER_KAPPAS,
    V31_WATER_KAPPAS,
    de_vig_prob,
    effective_line,
    derive_market_eff_lines,
    estimate_half_corner_hcap,
    estimate_shifted_hk,
    derive_team_totals,
    fit_v32_causal_kappas,
    to_hk,
)
from model.pipelines.paths import cache_path, dataset_path
from model.features.v2_loaders import (
    EARLY_GUARDED_COLUMNS, coach_cutoff_day, coach_projection, fifa_window_features, fifa_window_row, select_active_coach_asof, target_market_stats, recent_total_history, load_settlement_events,
    _bayes, _db_stat_fingerprint, _ewm_unit, _extract_11v11_metrics, _fast_loads,
    _file_sha256, _fixture_ids_i64, _form_profile, _id_batches, _load_espn_lineups,
    _match_signatures, _norm_form_str, _parse_espn_summary_obj, _parse_iso_dt,
    _match_11v11, _plan_incremental, _py_mean, _py_nanmean, _py_std, _quarter_settle,
    _reference_dependency_fingerprint as _reference_dependency_fingerprint_impl,
    _select_titan_quote, _select_tm_market_value, _sf, _to_plain_state,
    _valid_generation, _write_generation_manifest,
)
from model.features.v3_common import (
    build_market_side_features, compute_live_xi_features, compute_live_xi_sides,
    compute_schedule_load,
    project_live_xi_features, project_team_total_features as _project_team_total_features,
)

OUT_PARQUET = dataset_path("big5_v2_dataset.parquet")
DEFAULT_CKPT_DIR = cache_path("builder_ckpt")
CKPT_SCHEMA_VER = 5
FIFA_CSV = _ROOT / "output" / "分析基础" / "球队FIFA国脚损耗.csv"


def _ha_history(hist_s: list, kind: str, market_key: str, idx_s: int) -> list:
    """按盘口方向筛选主客场历史记录。"""
    ha_target = (idx_s == 0 if kind == "hcap" else
                 (market_key.startswith("home_") if kind == "team_total" else True))
    return [x for x in hist_s if x[3] == ha_target]


def _team_prior_values(state: Mapping, league: str, home: str, away: str, market_key: str, history_key: str) -> tuple[float, float]:
    """跨季单队盘先验沿用实际归档键。"""
    prior_key = history_key if market_key.startswith(("home_", "away_")) else market_key
    return state.get((league, home, prior_key), 0.0), state.get((league, away, prior_key), 0.0)


def _hcap_edges(ev_h: float, ev_a: float, ev_h_r5: float, ev_a_r5: float,
                sos_h: float, sos_a: float, line: float, effective: float,
                idx_side: int, is_half: bool, feature_version: str,
                home_ratio: float = 0.45, away_ratio: float = 0.45) -> tuple[float, float, float, float, float]:
    """统一离线/线上让盘差分口径；V2 保留原值，V3 将球队基本面转向选单方向。"""
    if feature_version == "v3":
        factor_h = home_ratio if is_half else 1.0
        factor_a = away_ratio if is_half else 1.0
        sign = 1.0 if idx_side == 0 else -1.0
        raw = sign * (ev_h * factor_h - ev_a * factor_a)
        recent = sign * (ev_h_r5 * factor_h - ev_a_r5 * factor_a)
        sos = sign * (sos_h * factor_h - sos_a * factor_a) + line
    else:
        factor = 0.45 if is_half else 1.0
        raw = (ev_h - ev_a) * factor
        recent = (ev_h_r5 - ev_a_r5) * factor
        sos = (sos_h - sos_a) * factor + line
    return raw, recent, sos, raw + effective, raw + line


def _titan_hk_to_decimal(value: float | None) -> float | None:
    """Titan 让角报价字段为港水，按来源格式固定加 1 转欧赔。"""
    return 1.0 + value if value is not None and value > 0.0 else value


def _titan_corner_values(open_values: tuple, close_values: tuple, early_track: bool) -> tuple:
    """早盘只取 Titan 开盘值；临盘沿用收盘值，开盘缺失时不借用终盘。"""
    return open_values if early_track else close_values


def _is_early_titan_track(out_path: Path) -> bool:
    """仅通过明确的早盘数据集路径标识识别早盘构建，不从决策时间推断轨道。"""
    path_key = out_path.stem.lower()
    return "early" in path_key or "cutoff_1900" in path_key


def _bayes_h1_ratio(sum_h1: float, sum_ft: float, prior_ratio: float = 0.45,
                    prior_n: float = 8.0) -> float:
    """由严格赛前累计的半场/全场总数平滑出队级比例。"""
    return min(0.65, max(0.25, (sum_h1 + prior_n * prior_ratio) / (sum_ft + prior_n)))


def _pitch_territory(team: dict, attacking: dict) -> tuple[float, float]:
    """读取 Pitch territory 新层级，缺失时兼容历史 attacking 层级。"""
    territory = team.get("territory") or {}
    field_tilt = _sf(territory.get("field_tilt"))
    box_entries = _sf(territory.get("box_entries"))
    if field_tilt is None:
        field_tilt = _sf(team.get("field_tilt") or attacking.get("field_tilt") or team.get("fieldTilt"))
    if box_entries is None:
        box_entries = _sf(attacking.get("touches_opp_box") or attacking.get("box_entries") or team.get("touches_opp_box"))
    return (field_tilt if field_tilt is not None else np.nan,
            box_entries if box_entries is not None else np.nan)


def _clean_half_label(half: float | None, full: float | None) -> float:
    """仅剔除负数或大于全场的半场标签；全场值由调用方原样保留。"""
    try:
        if half is None or full is None or float(half) < 0 or float(half) > float(full):
            return np.nan
        return float(half)
    except (TypeError, ValueError):
        return np.nan


def _hcap_history_views(home_rows: list, away_rows: list, feature_version: str) -> tuple[list, list]:
    """V3 历史行本身已是所属球队视角；V2 保留查询时的旧翻转逻辑。"""
    if feature_version == "v3":
        return list(home_rows), list(away_rows)
    return list(home_rows), [(REV_OUTCOME[x[0]], -x[1], -x[2], x[3]) for x in away_rows]


def _reference_dependency_fingerprint(db_path):
    # 保留构建器模块的路径覆写入口，便于测试与本地数据目录切换。
    return _reference_dependency_fingerprint_impl(db_path, root=_ROOT, fifa_csv=FIFA_CSV)

WIN_SET = {"全赢", "半赢"}
UNB_SET = {"全赢", "半赢", "走盘"}


def _ref_mkt_update(ref_norm, mcat, kind, outcome, is_star):
    """仅真实报价盘更新裁判桶，并保持 v2_prematch.py 使用的三元组键结构。"""
    if ref_norm and outcome in SCORE_UNIT and not is_star:
        return ((ref_norm, mcat, kind), float(SCORE_UNIT[outcome]))
    return None


def load_checkpoint_dict(path: Path | str) -> dict:
    """优先用标准 pickle 读取字典检查点（18× 提速），非标准/压缩格式自动回退 joblib。"""
    target = Path(path)
    try:
        with target.open("rb") as fh:
            state = pickle.load(fh)
            if isinstance(state, dict) and not fh.read(1):
                return state
    except (pickle.UnpicklingError, EOFError, ValueError, TypeError, AttributeError, ImportError):
        pass
    state = joblib.load(target)
    if not isinstance(state, dict):
        raise ValueError("滚动检查点必须为字典")
    return state


def save_checkpoint_dict(payload: dict, path: Path | str) -> None:
    """用标准 pickle 协议 5 原子写出字典检查点，避免 joblib 逐元素打包开销。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as fh:
            pickle.dump(payload, fh, protocol=5)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def build_big5_v2_dataset(
    db_path: Path | str = DB,
    out_path: Path | None = None,
    incremental: bool = False,
    checkpoint_dir: Path | str = DEFAULT_CKPT_DIR,
    cutoff_utc: str | None = None,
    feature_version: str = "v2",
    decision_as_of_utc: str | None = None,
    water_kappas: Mapping[str, float] | str | None = None,
    ckpt_only: bool = False,
    ckpt_path: Path | str | None = None,
    strict_early_1900: bool = False,
    t20_replay=None,
    feature_missing_contract=None,
) -> pd.DataFrame:
    """构建五大联赛统一零泄露底表；V3 使用独立文件，默认 V2 输出保持不变。"""
    if feature_missing_contract is not None:
        from model.features.v4_missing_contract import require_generation
        require_generation(feature_missing_contract)
        if (not strict_early_1900 or out_path is None or Path(out_path).exists() or ckpt_path
                or (Path(checkpoint_dir) != DEFAULT_CKPT_DIR and Path(checkpoint_dir).exists())):
            raise ValueError("native Early six requires fresh strict output and a fresh separate checkpoint")
    if feature_version not in {"v2", "v3"}:
        raise ValueError("feature_version 仅支持 'v2' 或 'v3'")
    use_v32_expanding_kappa = isinstance(water_kappas, str) and water_kappas == "v32_expanding"
    use_poisson_kappa = isinstance(water_kappas, str) and water_kappas == "poisson"
    if isinstance(water_kappas, str) and not (use_v32_expanding_kappa or use_poisson_kappa):
        raise ValueError(f"不支持的字符串 water_kappas 模式：{water_kappas}")
    profile_kappas = ({} if use_poisson_kappa else DEFAULT_WATER_KAPPAS
                      if (water_kappas is None or use_v32_expanding_kappa) else water_kappas)
    kappa_profile = (
        "poisson" if use_poisson_kappa
        else "v32_expanding" if use_v32_expanding_kappa
        else "v31" if dict(profile_kappas) == V31_WATER_KAPPAS
        else "v30" if dict(profile_kappas) == DEFAULT_WATER_KAPPAS
        else "custom"
    )
    kappa_fingerprint = hashlib.sha256(
        json.dumps(
            {"mode": kappa_profile, "base": dict(profile_kappas)},
            sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if t20_replay is not None and (feature_version != "v3" or not use_poisson_kappa or incremental or ckpt_only or strict_early_1900 or decision_as_of_utc is not None):
        raise ValueError("T20 replay requires a fresh, in-memory V3/Poisson history")
    if strict_early_1900:
        if feature_version != "v3" or not use_poisson_kappa:
            raise ValueError("严格 Early 六列来源应与 V32 基座同 V3/poisson 合同")
        if decision_as_of_utc is not None or incremental or ckpt_only:
            raise ValueError("严格 Early 43F 使用独立全量 19:00 代际，不复用已有检查点")
        if out_path is None or Path(out_path).stem in {"big5_v2_dataset", "big5_v3_dataset",
                                                       "big5_v31_dataset", "big5_v32_dataset"}:
            raise ValueError("严格 Early 43F 需要显式的新底表路径")
        if ckpt_path is None and Path(checkpoint_dir) == DEFAULT_CKPT_DIR:
            checkpoint_dir = Path(out_path).parent / (Path(out_path).stem + "_ckpt")
    if decision_as_of_utc is not None or use_v32_expanding_kappa:
        # 决策时点回放或按季因果滚动 κ 需从完整历史推进，避免与静态检查点串用。
        incremental = False
    if out_path is None:
        filename = (
            "big5_v32_dataset.parquet" if kappa_profile in {"v32_expanding", "poisson"}
            else "big5_v31_dataset.parquet" if kappa_profile == "v31"
            else f"big5_{feature_version}_dataset.parquet"
        )
        out_path = dataset_path(filename)
    out_path = Path(out_path)
    early_titan_track = _is_early_titan_track(out_path)
    if not ckpt_only and feature_version == "v3" and out_path.resolve() == OUT_PARQUET.resolve():
        raise ValueError("V3 输出不能覆盖现役 V2 底表")
    t0 = time.monotonic()
    phase_t = t0
    ckpt_file = Path(ckpt_path) if ckpt_path is not None else Path(checkpoint_dir) / f"{out_path.stem}_state.joblib"
    ckpt_dir = ckpt_file.parent
    if Path(db_path).resolve() == ckpt_file.resolve() or (
        not ckpt_only and Path(db_path).resolve() == out_path.resolve()
    ):
        raise ValueError("检查点和底表均不得覆盖主库")

    if strict_early_1900 and any(p.exists() for p in (out_path, ckpt_file, ckpt_dir / "generation_manifest.json")):
        raise ValueError("严格六列来源及其检查点必须使用全新路径，不覆盖已有代际")

    def _save_checkpoint(payload: dict) -> None:
        save_checkpoint_dict(payload, ckpt_file)

    db_stat = _db_stat_fingerprint(db_path)
    # 检查点专用任务独立于完整底表的代际清单；常规增量仍校验成对产物。
    reference_fp = None
    if not ckpt_only:
        reference_fp = hashlib.sha256(
            f"{_reference_dependency_fingerprint(db_path)}:{kappa_profile}:{kappa_fingerprint}".encode("utf-8")
        ).hexdigest()
    saved_state = None
    if incremental and ckpt_file.is_file() and (
        ckpt_only or (out_path.exists() and _valid_generation(out_path, ckpt_file, ckpt_dir, reference_fp))
    ):
        try:
            candidate = load_checkpoint_dict(ckpt_file)
            if (
                candidate.get("ckpt_schema_ver") == CKPT_SCHEMA_VER
                and candidate.get("feature_version", feature_version) == feature_version
                and candidate.get("kappa_profile") == kappa_profile
                and candidate.get("kappa_fingerprint") == kappa_fingerprint
                and candidate.get("decision_as_of_utc") is None
                and not candidate.get("strict_early_1900", False)
                and isinstance(candidate.get("history_buffer"), dict)
                and "max_processed_kickoff_utc" in candidate
                and isinstance(candidate.get("match_signatures"), dict)
            ):
                saved_state = candidate
        except (OSError, ValueError, TypeError, AttributeError, EOFError, pickle.UnpicklingError, ImportError):
            # 检查点损坏时从完赛事实重建。
            pass

    if saved_state is not None and (
        (ckpt_only or saved_state.get("reference_fp") == reference_fp)
        and saved_state.get("db_stat_fingerprint") == db_stat
        and saved_state.get("cutoff_utc") == cutoff_utc
    ):
        print(f"[v2_builder] 增量模式命中文件状态指纹：无数据库变更，耗时 {time.monotonic() - t0:.2f}s", flush=True)
        if ckpt_only:
            return pd.DataFrame()
        df_existing = pd.read_parquet(out_path)
        if "match_id" in df_existing:
            df_existing["match_id"] = pd.to_numeric(df_existing["match_id"], errors="raise").astype("int64")
        return df_existing
    print("[v2_builder] 1/5 加载比赛脊柱、裁判多周期与跨季状态底座...", flush=True)
    spine = build_match_spine(db_path=db_path, leagues=BIG5_LEAGUES)
    if t20_replay is None:
        spine = spine[spine["status"] == "finished"].copy()
    if t20_replay is not None:
        spine = t20_replay.spine(spine)
    elif strict_early_1900:
        # 12:00 BJT 切销售日；19:00 前已经开球的场次只作为后续成熟历史。
        ko = pd.to_datetime(spine["kickoff_utc"], format="mixed", utc=True)
        early = (ko - pd.Timedelta(hours=4)).dt.floor("D") + pd.Timedelta(hours=11)
        spine["effective_as_of_utc"] = early.where(early <= ko, ko)
        spine["decision_as_of_utc"] = spine["effective_as_of_utc"]
        spine = spine.sort_values(["effective_as_of_utc", "kickoff_utc", "fixture_id"], kind="stable")
    elif decision_as_of_utc is not None:
        decision_dt = _parse_iso_dt(decision_as_of_utc)
        spine["decision_as_of_utc"] = decision_dt.isoformat()
        spine["effective_as_of_utc"] = spine["kickoff_utc"].map(
            lambda value: min(decision_dt, _parse_iso_dt(value))
        )
        spine = spine.sort_values(["effective_as_of_utc", "kickoff_utc", "fixture_id"], kind="stable")
    else:
        spine = spine.sort_values(["kickoff_utc", "fixture_id"], kind="stable")
    spine = spine.reset_index(drop=True)
    if cutoff_utc is not None:
        spine = spine[spine["kickoff_utc"] <= str(cutoff_utc)].reset_index(drop=True)
    spine["season_norm"] = spine["season"].map(normalize_season)
    # 显式锁定 64 位 ID；Windows 环境下不得依赖平台默认 int 宽度。
    spine["fixture_id"] = _fixture_ids_i64(spine["fixture_id"])
    print(f"[v2_builder] 阶段耗时：脊柱 {time.monotonic() - phase_t:.1f}s；场次={len(spine):,}", flush=True)
    phase_t = time.monotonic()

    df_existing: pd.DataFrame | None = None
    ckpt_state: dict | None = None
    processed_fids: set[np.int64] = set()
    match_signatures: dict[int, str] = {}
    season_snapshots: dict[str, dict] = {}
    if saved_state is not None:
        old_signatures = {int(k): str(v) for k, v in saved_state["match_signatures"].items()}
        old_meta = {int(k): v for k, v in saved_state.get("fixture_meta", {}).items()}
        season_snapshots = dict(saved_state.get("season_snapshots", {}))
        signature_spine = spine
        if ckpt_only:
            # 保留已签名的旧前缀，只复查新 ID 和近 14 天。手工修订更早赛果后去掉 --incremental 全量重签。
            kickoffs = pd.to_datetime(spine["kickoff_utc"], utc=True, format="mixed")
            recent_start = kickoffs.max() - pd.Timedelta(days=14)
            signature_spine = spine.loc[kickoffs.ge(recent_start) | ~spine["fixture_id"].isin(old_signatures)]
            match_signatures = {fid: old_signatures[fid] for fid in spine["fixture_id"] if fid in old_signatures}
        with closing(open_readonly_db(db_path)) as signature_conn:
            match_signatures.update(_match_signatures(signature_conn.cursor(), signature_spine))
        plan = _plan_incremental(spine, old_signatures, match_signatures, old_meta, season_snapshots)
        if plan["action"] == "noop":
            saved_state["db_stat_fingerprint"] = db_stat
            saved_state["cutoff_utc"] = cutoff_utc
            if not ckpt_only:
                saved_state["reference_fp"] = reference_fp
                df_existing = pd.read_parquet(out_path)
                if "match_id" in df_existing:
                    df_existing["match_id"] = pd.to_numeric(df_existing["match_id"], errors="raise").astype("int64")
            if db_stat != _db_stat_fingerprint(db_path):
                raise RuntimeError("构建期间 SQLite 数据代际发生变化，请重新运行")
            _save_checkpoint(saved_state)
            if not ckpt_only:
                _write_generation_manifest(out_path, ckpt_file, ckpt_dir, reference_fp)
            print(f"[v2_builder] 增量模式命中检查点：无完赛输入变更，耗时 {time.monotonic() - t0:.2f}s", flush=True)
            return pd.DataFrame() if ckpt_only else df_existing
        if plan["action"] == "append":
            ckpt_state = saved_state
            processed_fids = {np.int64(fid) for fid in old_signatures}
            print(f"[v2_builder] 增量续算：新增 {len(plan['new_ids']):,} 场；已复查的历史签名未变。", flush=True)
        elif plan["action"] == "rollback":
            impacted_season, rollback_kickoff = plan["season"], plan["kickoff"]
            rollback_state = season_snapshots[impacted_season]["state"]
            if "history_buffer" in rollback_state and "max_processed_kickoff_utc" in rollback_state:
                ckpt_state = dict(rollback_state)
                processed_fids = set(spine.loc[spine["kickoff_utc"] < rollback_kickoff, "fixture_id"])
                season_snapshots = {k: v for k, v in season_snapshots.items() if str(v["start_kickoff"]) < rollback_kickoff}
                print(f"[v2_builder] 历史修订回滚：从 {impacted_season} 赛季起点 {rollback_kickoff} 局部重放。", flush=True)
        if ckpt_state is None:
            season_snapshots = {}
            print("[v2_builder] 历史变更无可用前置快照，退回全量重算。", flush=True)
        elif not ckpt_only:
            df_existing = pd.read_parquet(out_path)
            if plan["action"] == "rollback" and "match_id" in df_existing:
                df_existing = df_existing.loc[df_existing["match_id"].astype("int64").isin(processed_fids)].copy()

    plan_mode = plan["action"] if saved_state is not None else "full"
    print(f"[v2_builder] 阶段耗时：检查点校验与规划 {time.monotonic() - phase_t:.1f}s；模式={plan_mode}", flush=True)
    phase_t = time.monotonic()
    target_spine = spine[~spine["fixture_id"].isin(processed_fids)] if processed_fids else spine
    # 仅保存状态时，裁判历史统计可省略；入队所需的规范裁判名仍走原解析器。
    referee_spine = target_spine if ckpt_only else spine
    ref_df = (compute_match_referee_features(referee_spine, db_path=db_path).set_index("fixture_id")
              if not referee_spine.empty else pd.DataFrame())
    state_df = (build_multi_season_state(spine, db_path=db_path).set_index("fixture_id")
                if not ckpt_only and not spine.empty else pd.DataFrame())
    print(f"[v2_builder] 阶段耗时：裁判与跨季状态 {time.monotonic() - phase_t:.1f}s", flush=True)
    phase_t = time.monotonic()

    fids = {int(x) for x in target_spine["fixture_id"].tolist()}
    eids = {str(x) for x in target_spine["espn_event_id"].dropna().tolist() if str(x)}
    pids = {str(x) for x in target_spine["pitch_id"].dropna().tolist() if str(x)}

    conn = open_readonly_db(db_path)
    try:
        cur = conn.cursor()
        # 1. fixtures.raw_json (半场比/角 + first_half 统计)
        raw_map: dict[int, dict] = {}
        for ids in _id_batches(fids):
            marks = ",".join("?" for _ in ids)
            for fid, rj in cur.execute(
                f"SELECT fixture_id, raw_json FROM fixtures WHERE fixture_id IN ({marks}) AND league_id IN ({','.join(str(FIVEDOLLAR_LEAGUES[l]) for l in BIG5_LEAGUES)}) AND status='finished'", ids
            ):
                if rj:
                    try:
                        raw_map[int(fid)] = _fast_loads(rj)
                    except (TypeError, ValueError):
                        pass

        # 2. fixture_odds.bet365_json
        b365_map: dict[int, dict] = {}
        quote_fids = fids if t20_replay is None else set()
        if t20_replay is not None:
            b365_map = t20_replay.load(conn, target_spine)
        for ids in _id_batches(quote_fids):
            marks = ",".join("?" for _ in ids)
            for fid, bj in cur.execute(f"SELECT fixture_id, bet365_json FROM fixture_odds WHERE fixture_id IN ({marks}) AND bet365_json IS NOT NULL", ids):
                try:
                    b365_map[int(fid)] = _fast_loads(bj)
                except (TypeError, ValueError):
                    pass

        # 3. titan_corner_odds（补齐 corner_asian：球探网符号相反需取负号，且水位为港水需 +1.0 转欧赔）
        titan_map: dict[int, tuple] = {}
        titan_quote_rows: dict[int, list[tuple[str, float, float, float]]] = defaultdict(list)
        titan_columns = {row[1] for row in cur.execute("PRAGMA table_info(titan_corner_odds)")}
        open_cols = tuple(
            name if name in titan_columns else "NULL"
            for name in ("corner_ah_open_line", "corner_ah_open_h", "corner_ah_open_a")
        )
        close_cols = ("corner_ah_close_line", "corner_ah_close_h", "corner_ah_close_a")
        selected_cols = open_cols if early_titan_track else close_cols
        line_col = selected_cols[0]
        for ids in _id_batches(quote_fids):
            marks = ",".join("?" for _ in ids)
            for fd_id, bookmaker, open_line, open_h, open_a, close_line, close_h, close_a in cur.execute(
                f"SELECT fivedollar_id, bookmaker, {', '.join(open_cols)}, {', '.join(close_cols)} "
                f"FROM titan_corner_odds WHERE fivedollar_id IN ({marks}) AND fivedollar_id IS NOT NULL "
                f"AND fivedollar_id != '' AND {line_col} IS NOT NULL "
                "AND (bookmaker LIKE '36%' OR bookmaker LIKE 'Crow%') "
                "ORDER BY CASE WHEN bookmaker LIKE '36%' THEN 0 ELSE 1 END", ids
            ):
                try:
                    fi = int(fd_id)
                    ca_line, ca_h, ca_a = _titan_corner_values(
                        (open_line, open_h, open_a), (close_line, close_h, close_a), early_titan_track,
                    )
                    ln_5d = -float(ca_line)
                    oh_f = _sf(ca_h)
                    oa_f = _sf(ca_a)
                    # Titan 的两侧报价字段是港水；转换按来源格式做，不能用数值阈值猜格式。
                    oh_dec = _titan_hk_to_decimal(oh_f)
                    oa_dec = _titan_hk_to_decimal(oa_f)
                    if oh_dec is not None and oa_dec is not None:
                        titan_quote_rows[fi].append((str(bookmaker), ln_5d, oh_dec, oa_dec))
                except (TypeError, ValueError):
                    pass
        for fi, quote_rows in titan_quote_rows.items():
            selected = _select_titan_quote(quote_rows)
            if selected is not None:
                titan_map[fi] = selected

        if not ckpt_only:
            # 4. fixture_odds_multi 仅取 opening 跨庄分歧（严禁读 closing）
            multi_open: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for ids in _id_batches(quote_fids):
                marks = ",".join("?" for _ in ids)
                for fid, oj in cur.execute(f"SELECT fixture_id, odds_json FROM fixture_odds_multi WHERE fixture_id IN ({marks}) AND odds_json IS NOT NULL", ids):
                    try:
                        od = _fast_loads(oj)
                    except (TypeError, ValueError):
                        continue
                    for mk in ("asian_handicap", "goal_line", "corner_line", "card_line"):
                        op = (od.get(mk) or {}).get("opening")
                        if isinstance(op, dict) and op.get("line") is not None:
                            v = _sf(op["line"])
                            if v is not None:
                                multi_open[int(fid)][mk].append(v)

        events_map = load_settlement_events(cur, fids)

        # 6. ESPN 首发 11 人与阵型
        espn_lineups = _load_espn_lineups(cur, eids)

        # 7. PitchAPI advanced field_tilt & box_touches（优先 context_raw，缺失时回退 pitch_raw）
        def _parse_pitch_extra(pstr: str) -> tuple[float, float, float, float] | None:
            try:
                d = _fast_loads(pstr)
                home_id = d.get("home_id")
                inner = (d.get("raw") or {}).get("data") if isinstance(d.get("raw"), dict) else d
                teams = inner.get("teams") if isinstance(inner, dict) else None
                if isinstance(teams, list) and len(teams) == 2:
                    side_d = {}
                    for idx_t, t_obj in enumerate(teams):
                        tid = (t_obj.get("team") or {}).get("id")
                        sd_k = ("home" if tid == home_id else "away") if home_id else ("home" if idx_t == 0 else "away")
                        att_blk = t_obj.get("attacking") or t_obj
                        side_d[sd_k] = _pitch_territory(t_obj, att_blk)
                    h_ft, h_bx = side_d.get("home", (np.nan, np.nan))
                    a_ft, a_bx = side_d.get("away", (np.nan, np.nan))
                    return (h_ft, a_ft, h_bx, a_bx)
            except (TypeError, ValueError):
                return None
            return None

        pitch_extra: dict[str, tuple[float, float, float, float]] = {}
        has_context_raw = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='context_raw'").fetchone()
        if has_context_raw:
            for ids in _id_batches(pids):
                marks = ",".join("?" for _ in ids)
                for mid, pstr in cur.execute(
                    f"SELECT match_id, payload FROM context_raw WHERE source='PitchAPI' AND kind='advanced' AND match_id IN ({marks})", ids
                ):
                    parsed = _parse_pitch_extra(pstr)
                    if parsed is not None:
                        pitch_extra[str(mid)] = parsed
        has_pitch_raw = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pitch_raw'").fetchone()
        missing_pids = pids - set(pitch_extra)
        if has_pitch_raw and missing_pids:
            for ids in _id_batches(missing_pids):
                marks = ",".join("?" for _ in ids)
                for pid_val, pstr in cur.execute(
                    f"SELECT pitch_id, payload FROM pitch_raw WHERE kind='advanced' AND pitch_id IN ({marks})", ids
                ):
                    parsed = _parse_pitch_extra(pstr)
                    if parsed is not None:
                        pitch_extra[str(pid_val)] = parsed

        # 8. TM 教练任期 & 俱乐部映射（按规范中文队名 + loose_key 精准映射至 tm_club_id）
        tm_club_by_lg_team: dict[tuple[str, str], str] = {}
        tm_club_by_loose: dict[str, str] = {}
        for cid, cname, lgs_str in cur.execute("SELECT tm_club_id, club_name, leagues FROM tm_clubs").fetchall():
            cid_s = str(cid)
            lk = loose_key(cname or "")
            if lk:
                tm_club_by_loose.setdefault(lk, cid_s)
            for lg_c in BIG5_LEAGUES:
                if not lgs_str or lg_c in str(lgs_str):
                    cn = translate_name(cname or "", league=lg_c)
                    if cn:
                        tm_club_by_lg_team[(lg_c, cn)] = cid_s
                    if lk:
                        tm_club_by_lg_team.setdefault((lg_c, lk), cid_s)

        if not ckpt_only:
            # 加载全部赛程（含欧战/杯赛）用于计算三明治赛程 & 休息天数
            all_schedule: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
            for lg_id, kutc, hname, aname in cur.execute(
                "SELECT league_id, kickoff_utc, home_team, away_team FROM fixtures "
                "WHERE lower(COALESCE(status,'')) NOT IN ('canceled','cancelled','postponed','abandoned')"
            ).fetchall():
                dt_obj = _parse_iso_dt(kutc)
                if dt_obj is None:
                    continue
                tag = "league" if int(lg_id) in FIVEDOLLAR_LEAGUES.values() else "cup"
                for nm in (hname, aname):
                    if nm:
                        all_schedule[nm].append((dt_obj, tag))
            for nm in all_schedule:
                all_schedule[nm].sort(key=lambda x: x[0])
            all_schedule_dates = {nm: [d for d, _ in rows] for nm, rows in all_schedule.items()}

        # TM 教练履历
        coach_tenures: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)  # tm_club_id -> [(coach_id, name, start, end)]
        for cid, coid, coname, sd, ed in cur.execute(
            "SELECT tm_club_id, coach_id, coach_name, start_date, end_date FROM tm_coach_tenures"
        ).fetchall():
            coach_tenures[str(cid)].append((str(coid), str(coname or ""), str(sd or ""), str(ed or "9999-12-31")))

        if not ckpt_only:
            # TM 身价按球员和赛季保存；构造某赛季特征时仅从当季及更早赛季选值。
            tm_val_season_map: dict[tuple[str, int], float] = {}
            for tmid, season_value, mv in cur.execute(
                "SELECT tm_player_id, season, market_value_eur FROM tm_player_roster "
                "WHERE tm_player_id IS NOT NULL AND season IS NOT NULL AND market_value_eur IS NOT NULL"
            ).fetchall():
                try:
                    key = (str(tmid), int(str(normalize_season(season_value))[:4]))
                    tm_val_season_map[key] = max(tm_val_season_map.get(key, float("-inf")), float(mv))
                except (TypeError, ValueError):
                    continue
            tm_val_by_player: dict[str, list[tuple[str, float]]] = defaultdict(list)
            for (pid, year), value in tm_val_season_map.items():
                tm_val_by_player[pid].append((str(year), value))
            for values in tm_val_by_player.values():
                values.sort(key=lambda x: x[0])
            def _tm_market_value(player_id: str, season_value: str) -> float:
                """取不晚于目标赛季的最近身价，避免未来赛季的最高值泄漏。"""
                return _select_tm_market_value(tm_val_by_player.get(player_id, ()), season_value)

            tm_abs_by_pid: dict[str, list[tuple[str, str, str]]] = defaultdict(list)  # tm_pid -> [(from_d, until_d, cat)]
            for tmid, atype, fd, ud in cur.execute(
                "SELECT tm_player_id, absence_type, from_date, until_date FROM tm_player_absences_history WHERE from_date IS NOT NULL"
            ).fetchall():
                if tmid and fd:
                    cat = "susp" if (atype or "").lower() == "suspension" else "inj"
                    tm_abs_by_pid[str(tmid)].append((str(fd)[:10], str(ud)[:10] if ud else "", cat))

    finally:
        conn.close()

    if not ckpt_only:
        # player_links 映射: espn_athlete_id <-> tm_player_id
        links_df = align_tm_espn_players(db_path=db_path)
        espn_to_tm: dict[str, str] = {}
        if not links_df.empty:
            for r in links_df.itertuples(index=False):
                if r.espn_athlete_id and r.tm_player_id:
                    espn_to_tm[str(r.espn_athlete_id)] = str(r.tm_player_id)

        # FIFA 窗口国脚损耗索引
        fifa_by_team_ssn: dict[tuple[str, str], list[dict]] = defaultdict(list)
        fifa_by_loose_ssn: dict[tuple[str, str], list[dict]] = defaultdict(list)
        fifa_calendar = defaultdict(set)
        fifa_source = FIFA_CSV if t20_replay is None else t20_replay.fifa_csv
        if (strict_early_1900 or t20_replay is not None) and not fifa_source.is_file():
            raise FileNotFoundError(fifa_source)
        if fifa_source.is_file():
            with open(fifa_source, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    end_d = _parse_iso_dt(r.get("窗口结束日期"))
                    if end_d is None:
                        continue
                    t_name = str(r.get("球队") or "").strip()
                    ssn = normalize_season(r.get("赛季"))
                    fifa_calendar[ssn].add(end_d)
                    w_row = fifa_window_row(r, end_d)
                    fifa_by_team_ssn[(t_name, ssn)].append(w_row)
                    # 为拉丁名未译成中文的球队（如 AC Ajaccio / Salernitana）建立非空 loose_key 兜底索引。
                    for alias in {t_name, str(r.get("球队英文名") or "").strip()}:
                        lk = loose_key(alias)
                        if lk:
                            fifa_by_loose_ssn[(lk, ssn)].append(w_row)

    print(f"[v2_builder] 阶段耗时：输入表加载 {time.monotonic() - phase_t:.1f}s；待展开={len(target_spine):,} 场", flush=True)
    phase_t = time.monotonic()
    print(f"[v2_builder] 2/5 原始表加载完毕 ({time.monotonic() - t0:.1f}s)，开始零泄露时序展开 7,619 场 × 21 市场...", flush=True)

    # -----------------------------------------------------------------------
    # 严格零泄露滚动状态容器
    # -----------------------------------------------------------------------
    # 1. 纯当季球队历史（每季清零）：(league, season, team)
    team_played_ssn: dict[tuple[str, str, str], int] = defaultdict(int)
    # 市场历史: (team, mkt_key) -> list[(outcome, line_f, act_f, is_home)]
    mkt_hist_ssn: dict[tuple[str, str, str, str], list[tuple[str, float, float, bool]]] = defaultdict(list)
    # 11v11 均势队列: (league, season, team) -> deque[(g90, c90, k90, late_c, h1_g_ratio, h1_c_ratio, ga, ca_opp, ka_opp, opp_team)]
    ev11_hist_ssn: dict[tuple[str, str, str], deque] = defaultdict(lambda: deque(maxlen=15))
    h1_ratio_state: dict[tuple[str, str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    # 球队滚动被攻/被角/被牌均值（用于 1-step 对手强度校正 SOS）
    team_concede_ssn: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pitch_hist_ssn: dict[tuple[str, str, str], deque] = defaultdict(lambda: deque(maxlen=15))
    # 跨季归档均值: (league, team) -> dict
    team_prev_ssn_style: dict[tuple[str, str], dict[str, float]] = {}
    team_prev_ssn_unit: dict[tuple[str, str, str], float] = {}
    last_season_by_lg: dict[str, str] = {}

    # 2. 跨季阵容与门将/阵型/主帅追踪
    team_recent_xi: dict[tuple[str, str], deque] = defaultdict(lambda: deque(maxlen=5))  # (lg, team) -> deque[set(eid)]
    team_season_xi_counts: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    team_prev_core_xi: dict[tuple[str, str], set[str]] = {}  # 上季出场>=10次主力集合
    team_last_gk: dict[tuple[str, str], str] = {}
    team_last_form: dict[tuple[str, str], str] = {}
    team_last_coach_end_prev: dict[tuple[str, str], str] = {}  # 上季末主帅 ID
    coach_games_cnt: dict[tuple[str, str, str], int] = defaultdict(int)  # (lg, team, coach_id)
    player_hist_stats: dict[str, deque] = defaultdict(lambda: deque(maxlen=10))  # eid -> deque[(fouls, cards)]
    ref_mkt_hist: dict[tuple[str, str, str], list[float]] = defaultdict(list)  # (ref_norm, mcat, kind) -> 基准向净胜 list

    if not ckpt_only:
        # 生成全局周轮次桶 (rel_round & season_round)
        first_dt = _parse_iso_dt(spine["kickoff_utc"].iloc[0]) if not spine.empty else None
        season_start_dt: dict[str, datetime] = {}
        for ssn, g in spine.groupby("season_norm"):
            season_start_dt[ssn] = _parse_iso_dt(g["kickoff_utc"].iloc[0])

    if ckpt_state is not None:
        team_played_ssn.update(ckpt_state.get("team_played_ssn", {}))
        mkt_hist_ssn.update(ckpt_state.get("mkt_hist_ssn", {}))
        h1_ratio_state.update(ckpt_state.get("h1_ratio_state", {}))
        for k_s, v_dq in ckpt_state.get("ev11_hist_ssn", {}).items():
            ev11_hist_ssn[k_s] = deque(v_dq, maxlen=15)
        for k_s, v_d in ckpt_state.get("team_concede_ssn", {}).items():
            for km, vl in v_d.items():
                team_concede_ssn[k_s][km] = list(vl)
        for k_s, v_dq in ckpt_state.get("pitch_hist_ssn", {}).items():
            pitch_hist_ssn[k_s] = deque(v_dq, maxlen=15)
        team_prev_ssn_style.update(ckpt_state.get("team_prev_ssn_style", {}))
        team_prev_ssn_unit.update(ckpt_state.get("team_prev_ssn_unit", {}))
        last_season_by_lg.update(ckpt_state.get("last_season_by_lg", {}))
        for k_s, v_dq in ckpt_state.get("team_recent_xi", {}).items():
            team_recent_xi[k_s] = deque(v_dq, maxlen=5)
        for k_s, v_d in ckpt_state.get("team_season_xi_counts", {}).items():
            team_season_xi_counts[k_s].update(v_d)
        team_prev_core_xi.update(ckpt_state.get("team_prev_core_xi", {}))
        team_last_gk.update(ckpt_state.get("team_last_gk", {}))
        team_last_form.update(ckpt_state.get("team_last_form", {}))
        team_last_coach_end_prev.update(ckpt_state.get("team_last_coach_end_prev", {}))
        coach_games_cnt.update(ckpt_state.get("coach_games_cnt", {}))
        for k_s, v_dq in ckpt_state.get("player_hist_stats", {}).items():
            player_hist_stats[k_s] = deque(v_dq, maxlen=10)
        ref_mkt_hist.update(ckpt_state.get("ref_mkt_hist", {}))

    rows_out: list[dict] = []
    history_buffer = HistoryEventBuffer()
    if ckpt_state is not None:
        history_buffer.restore_state(ckpt_state["history_buffer"])
    max_processed_kickoff_utc = (
        ckpt_state["max_processed_kickoff_utc"] if ckpt_state is not None else None
    )

    def _capture_rolling_state() -> dict:
        """在赛季首场之前保存可恢复的轻量滚动状态，用于历史修订局部重放。"""
        return copy.deepcopy(_to_plain_state({
            "team_played_ssn": team_played_ssn, "mkt_hist_ssn": mkt_hist_ssn,
            "ev11_hist_ssn": ev11_hist_ssn, "team_concede_ssn": team_concede_ssn,
            "h1_ratio_state": h1_ratio_state,
            "pitch_hist_ssn": pitch_hist_ssn, "team_prev_ssn_style": team_prev_ssn_style,
            "team_prev_ssn_unit": team_prev_ssn_unit, "last_season_by_lg": last_season_by_lg,
            "team_recent_xi": team_recent_xi, "team_season_xi_counts": team_season_xi_counts,
            "team_prev_core_xi": team_prev_core_xi, "team_last_gk": team_last_gk,
            "team_last_form": team_last_form, "team_last_coach_end_prev": team_last_coach_end_prev,
            "coach_games_cnt": coach_games_cnt, "player_hist_stats": player_hist_stats,
            "ref_mkt_hist": ref_mkt_hist,
            # 赛季回滚快照也要保留缓冲队列，否则快照尾部的比赛会永久丢失。
            "history_buffer": history_buffer.export_state(),
            "max_processed_kickoff_utc": max_processed_kickoff_utc,
        }))

    def _flush(as_of: str | None = None, force: bool = False) -> None:
        # 完赛状态至少滞后 150 分钟才可进入后续比赛的历史特征。
        for event in history_buffer.drain_ready(as_of, force=force):
            u = event["payload"]
            lg, ssn, ht, at = u["league"], u["season_norm"], u["norm_home"], u["norm_away"]
            team_played_ssn[(lg, ssn, ht)] += 1
            team_played_ssn[(lg, ssn, at)] += 1
            for side, opp_t, tname in (("home", at, ht), ("away", ht, at)):
                s_c = "h" if side == "home" else "a"
                o_c = "a" if side == "home" else "h"
                if u["ev11"]["has_ev11"] > 0.5:
                    ev11_hist_ssn[(lg, ssn, tname)].append((
                        u["ev11"][f"{s_c}_g90"], u["ev11"][f"{s_c}_c90"],
                        u["ev11"][f"{s_c}_k90"], u["ev11"][f"{s_c}_late_cor"],
                        u["h1_ratios"][f"{s_c}_g"], u["h1_ratios"][f"{s_c}_c"],
                        opp_t,
                    ))
                if feature_version == "v3":
                    for cat, h_key, ft_key in (
                        ("goal", f"{s_c}_g", f"{s_c}_g"),
                        ("corner", f"{s_c}_c", f"{s_c}_c"),
                        ("card", f"{s_c}_k", f"{s_c}_k"),
                    ):
                        half_v = u["half_act"].get(h_key)
                        full_v = u["raw_act"].get(ft_key)
                        if half_v is not None and full_v is not None and not pd.isna(half_v) and not pd.isna(full_v) and 0 <= half_v <= full_v:
                            ratio_totals = h1_ratio_state[(lg, ssn, tname, cat)]
                            ratio_totals[0] += float(half_v)
                            ratio_totals[1] += float(full_v)
                # 记录每队历史被攻/被角/被牌均值（用于 1-step SOS 对手强度校正）
                for k_m, v_c in (("goal", u["raw_act"][f"{o_c}_g"]), ("corner", u["raw_act"][f"{o_c}_c"]), ("card", u["raw_act"][f"{o_c}_k"])):
                    if v_c is not None:
                        team_concede_ssn[(lg, ssn, tname)][k_m].append(float(v_c))
                if u["pitch_ex"] is not None:
                    ft_v = u["pitch_ex"][0 if side == "home" else 1]
                    bx_v = u["pitch_ex"][2 if side == "home" else 3]
                    pitch_hist_ssn[(lg, ssn, tname)].append((ft_v, bx_v))
                if u["coach_ids"][side]:
                    coach_games_cnt[(lg, tname, u["coach_ids"][side])] += 1
                    # 教练状态随该场赛果一起越过 150 分钟缓冲后才更新。
                    team_last_coach_end_prev[(lg, tname)] = u["coach_ids"][side]
                xi_info = u["xi"].get(side)
                if xi_info:
                    st_set = set(xi_info["starters"])
                    team_recent_xi[(lg, tname)].append(st_set)
                    for eid in st_set:
                        team_season_xi_counts[(lg, ssn, tname)][eid] += 1
                        if eid in xi_info["p_stats"]:
                            player_hist_stats[eid].append(xi_info["p_stats"][eid])
                    team_last_gk[(lg, tname)] = xi_info["gk"]
                    if xi_info["formation"]:
                        team_last_form[(lg, tname)] = xi_info["formation"]
            for (t_key, m_key), tup in u["mkt_updates"]:
                mkt_hist_ssn[(lg, ssn, t_key, m_key)].append(tup)
            for rk_m, rv_u in u.get("ref_mkt_updates", []):
                ref_mkt_hist[rk_m].append(rv_u)
            for ks in u.get("kappa_updates", []):
                kappa_hist_samples.append(ks)

    def _archive_season(lg: str, new_ssn: str) -> None:
        prev_ssn = last_season_by_lg.get(lg)
        if prev_ssn and prev_ssn != new_ssn:
            for (k_lg, k_ssn, k_t), counts in team_season_xi_counts.items():
                if k_lg == lg and k_ssn == prev_ssn:
                    core = {eid for eid, c in counts.items() if c >= 8}
                    if core:
                        team_prev_core_xi[(lg, k_t)] = core
            for (k_lg, k_ssn, k_t), dq in ev11_hist_ssn.items():
                if k_lg == lg and k_ssn == prev_ssn and len(dq) >= 5:
                    team_prev_ssn_style[(lg, k_t)] = {
                        "g90": float(_py_nanmean([x[0] for x in dq])),
                        "c90": float(_py_nanmean([x[1] for x in dq])),
                        "k90": float(_py_nanmean([x[2] for x in dq])),
                        "late_c": float(_py_nanmean([x[3] for x in dq])),
                    }
            for (k_lg, k_ssn, k_t, m_key), lst in mkt_hist_ssn.items():
                if k_lg == lg and k_ssn == prev_ssn and len(lst) >= 5:
                    team_prev_ssn_unit[(lg, k_t, m_key)] = float(_py_mean([SCORE_UNIT.get(x[0], 0.0) for x in lst]))
        last_season_by_lg[lg] = new_ssn

    kappa_hist_samples: list[tuple[str, str, float, float]] = []
    season_kappa_cache: dict[str, dict[str, float]] = {}

    for row in target_spine.itertuples(index=False):
        k_utc = row.kickoff_utc
        effective_as_of = getattr(row, "effective_as_of_utc", None) or k_utc
        _flush(str(effective_as_of))
        if max_processed_kickoff_utc is None or str(k_utc) > max_processed_kickoff_utc:
            max_processed_kickoff_utc = str(k_utc)

        fid = int(row.fixture_id)
        lg = row.league
        ssn = row.season_norm
        if use_v32_expanding_kappa:
            if ssn not in season_kappa_cache:
                # 方案 A：仅用严格早于当前赛季的已完赛历史 + 轻度收缩到先验。
                if kappa_hist_samples:
                    kh_df = pd.DataFrame(
                        kappa_hist_samples,
                        columns=["season", "kappa_key", "probability_minus_half", "actual_minus_line"],
                    )
                else:
                    kh_df = None
                season_kappa_cache[ssn] = fit_v32_causal_kappas(kh_df, ssn, fallback=profile_kappas)
            cur_kappas = season_kappa_cache[ssn]
        else:
            cur_kappas = profile_kappas
        if not ckpt_only:
            ready_at_iso = compute_ready_at(
                k_utc,
                available_at=getattr(row, "available_at", None),
                actual_end_at=getattr(row, "actual_end_at", None),
                label_available_at=getattr(row, "label_available_at", None),
            ).isoformat()

        if t20_replay is None and ssn not in season_snapshots:
            # 先记录赛季边界状态，再处理该场，确保快照不含本场或同时间比赛更新。
            season_snapshots[ssn] = {"start_kickoff": str(k_utc), "state": _capture_rolling_state()}
        ht, at = row.norm_home, row.norm_away
        _archive_season(lg, ssn)

        if not ckpt_only:
            k_dt = _parse_iso_dt(k_utc)
            rel_round = int((k_dt - first_dt).days // 7) if (k_dt and first_dt) else 0
            ssn_round = int((k_dt - season_start_dt[ssn]).days // 7) + 1 if (k_dt and ssn in season_start_dt) else 1

        raw = raw_map.get(fid, {})
        b365 = b365_map.get(fid, {})
        ev_list = events_map.get(fid)

        # 提取完整赛果（含半场球/角、两黄变红精确牌）
        goals_obj = raw.get("goals") or {}
        corners_obj = raw.get("corners") or {}
        hg = int(row.home_goals) if pd.notna(row.home_goals) else goals_obj.get("home")
        ag = int(row.away_goals) if pd.notna(row.away_goals) else goals_obj.get("away")
        hg_h1 = goals_obj.get("half_home")
        ag_h1 = goals_obj.get("half_away")
        hc = int(row.home_corners) if pd.notna(row.home_corners) else corners_obj.get("home")
        ac = int(row.away_corners) if pd.notna(row.away_corners) else corners_obj.get("away")
        hc_h1 = corners_obj.get("half_home")
        ac_h1 = corners_obj.get("half_away")
        if feature_version == "v3":
            # 半场大于全场属于脏标签：隔离半场值，不影响通过核验的全场市场。
            hg_h1, ag_h1 = _clean_half_label(hg_h1, hg), _clean_half_label(ag_h1, ag)
            hc_h1, ac_h1 = _clean_half_label(hc_h1, hc), _clean_half_label(ac_h1, ac)

        hec = effective_cards(row.home_yellows, row.home_reds, events=ev_list, team="home") if pd.notna(row.home_yellows) else None
        aec = effective_cards(row.away_yellows, row.away_reds, events=ev_list, team="away") if pd.notna(row.away_yellows) else None
        h_k_h1 = a_k_h1 = None
        if ev_list:
            # 事件缺少分段牌统计时，以 45 分钟前的同源事件计半场牌数。
            h_k_h1 = sum(1 for ev in ev_list if isinstance(ev, dict) and ev.get("team") == "home"
                         and ev.get("type") in ("yellow_card", "red_card") and isinstance(ev.get("minute"), (int, float)) and ev["minute"] <= 45)
            a_k_h1 = sum(1 for ev in ev_list if isinstance(ev, dict) and ev.get("team") == "away"
                         and ev.get("type") in ("yellow_card", "red_card") and isinstance(ev.get("minute"), (int, float)) and ev["minute"] <= 45)

        # 裁判名称与名单进入历史状态，数值上下文只服务于构表。
        ref_r = ref_df.loc[fid] if fid in ref_df.index else None
        ref_norm = str(ref_r["referee_norm"]) if (ref_r is not None and pd.notna(ref_r["referee_norm"])) else ""
        mature_ref_norm = ref_norm
        # 历史主裁属于赛前数天已定型的客观事实，真 T-20 回放按历史事实放行，不因当年无实时快照而清空。
        # 裁判名有效性是逐场元数据；占位文本不得被当作真实主裁。
        referee_valid = bool(ref_norm.strip() and ref_norm.strip().casefold() not in {"unknown", "unk", "none", "null", "n/a", "na", "tbd", "待定", "未知", "无"})
        if not ckpt_only:
            st_r = state_df.loc[fid] if fid in state_df.index else None
            ref_values = ref_r.to_dict() if ref_r is not None else {}
            state_values = st_r.to_dict() if st_r is not None else {}
        pid = str(row.pitch_id) if pd.notna(row.pitch_id) and row.pitch_id else ""
        eid = str(row.espn_event_id) if pd.notna(row.espn_event_id) and row.espn_event_id else ""
        xi_match = espn_lineups.get(eid, {})
        # 临场首发 11 人于赛前 60 分钟官宣，历史赛季优先使用实采快照，未部署实采的历史场次放行 ESPN 历史首发事实。
        forecast_xi = (t20_replay.xi.get(fid) or xi_match) if t20_replay is not None else xi_match
        native_live = t20_replay is not None and getattr(t20_replay, "feature_missing_contract", None) is not None
        if native_live:
            from model.features.v4_missing_contract import complete_xi, require_generation, supported_coach
            require_generation(t20_replay.feature_missing_contract)
            if not complete_xi(forecast_xi):
                forecast_xi = {}

        # 主帅与阵容连续性门控（精准对齐 tm_clubs 俱乐部名）
        coach_ids: dict[str, str] = {"home": "", "away": ""}
        cont_w: dict[str, float] = {"home": 0.0, "away": 0.0}
        new_coach_w5: dict[str, float] = {"home": 0.0, "away": 0.0}
        k_date_str = str(row.kickoff_date or "")[:10]
        strict_clock = effective_as_of if strict_early_1900 or t20_replay is not None else None
        for side, raw_nm, tname in (("home", row.home_team, ht), ("away", row.away_team, at)):
            cid_tm = (
                tm_club_by_lg_team.get((lg, tname))
                or tm_club_by_lg_team.get((lg, loose_key(raw_nm or "")))
                or tm_club_by_loose.get(loose_key(raw_nm or ""), "")
            )
            c_id = ""
            if strict_clock is not None:
                day = coach_cutoff_day(k_dt, strict_clock, lg)
                records = coach_tenures.get(cid_tm, ())
                c_id = (supported_coach(records, k_dt, strict_clock, lg) if native_live
                        else select_active_coach_asof(records, day))
            elif cid_tm and cid_tm in coach_tenures:
                for coid, _, sd, ed in coach_tenures[cid_tm]:
                    if sd <= k_date_str <= ed:
                        c_id = coid
                        break
            coach_ids[side] = c_id
            if not ckpt_only:
                prev_core = team_prev_core_xi.get((lg, tname), set())
                recent_pool = set().union(*team_recent_xi.get((lg, tname), ()))
                ret_ratio = (len(prev_core & recent_pool) / len(prev_core)) if (prev_core and recent_pool) else (0.65 if prev_core else 0.0)
                prev_c = team_last_coach_end_prev.get((lg, tname), "")
                same_c = 1.0 if (c_id and prev_c and c_id == prev_c) else 0.35
                cont_w[side] = same_c * ret_ratio if prev_core else 0.0
                if c_id:
                    cg = coach_games_cnt.get((lg, tname, c_id), 0)
                    new_coach_w5[side] = 1.0 if cg < 5 else 0.0
                elif strict_clock is not None:
                    cont_w[side] = new_coach_w5[side] = np.nan

        if not ckpt_only:
            # TM 伤停折损（纯早盘）
            tm_inj = {"home": 0.0, "away": 0.0}
            tm_fresh = {"home": 0.0, "away": 0.0}
            tm_susp = {"home": 0.0, "away": 0.0}
            tm_inj_lag1d = {"home": 0.0, "away": 0.0}
            tm_fresh_lag1d = {"home": 0.0, "away": 0.0}
            tm_susp_lag1d = {"home": 0.0, "away": 0.0}
            missing_eids: set[str] = set()
            for side, tname in (("home", ht), ("away", at)):
                recent_xi_list = list(team_recent_xi.get((lg, tname), ()))
                if not recent_xi_list:
                    continue
                cand_eids = set().union(*recent_xi_list)
                for p_eid in cand_eids:
                    tm_pid = espn_to_tm.get(p_eid)
                    if not tm_pid:
                        continue
                    is_abs = False
                    is_susp = False
                    d_abs = 14.0
                    for fd_s, ud_s, cat in tm_abs_by_pid.get(tm_pid, ()):
                        eff_ud = ud_s if ud_s else "9999-12-31"
                        if fd_s <= k_date_str <= eff_ud:
                            if ud_s or (_parse_iso_dt(k_date_str) - _parse_iso_dt(fd_s)).days <= 28:
                                is_abs = True
                                if cat == "susp":
                                    is_susp = True
                                d_abs = max(0.0, float((_parse_iso_dt(k_date_str) - _parse_iso_dt(fd_s)).days))
                                break
                    if is_abs:
                        # 直接记录与 starters 同体系的 ESPN 球员 ID，供 unexpected_out 准确剔除已知伤停。
                        missing_eids.add(p_eid)
                        apps_r = sum(1 for s_xi in recent_xi_list if p_eid in s_xi)
                        dec = compute_absence_decay(d_abs, appearances=apps_r)
                        mv_w = min(2.5, math.log1p(_tm_market_value(tm_pid, ssn) / 1e6) * 0.4)
                        w = dec["cold_start_weight"] * max(0.4, mv_w)
                        if is_susp:
                            tm_susp[side] += w
                        else:
                            tm_inj[side] += w
                            if dec["injury_stage"] == "fresh":
                                tm_fresh[side] += w
                        if fd_s < k_date_str:
                            # lag1d 仅纳入 from_date 严格早于比赛日期的伤停记录。
                            if is_susp:
                                tm_susp_lag1d[side] += w
                            else:
                                tm_inj_lag1d[side] += w
                                if dec["injury_stage"] == "fresh":
                                    tm_fresh_lag1d[side] += w

            # 赛程间隔与三明治负荷 + FIFA 窗口
            sched_f = {"home": (7.0, 1.0, 2.0, 0.0), "away": (7.0, 1.0, 2.0, 0.0)}
            schedule_history_missing = True
            fifa_f = {"home": (0.0, 0.0, 0.0, 0.0), "away": (0.0, 0.0, 0.0, 0.0)}
            for side, raw_nm, tname in (("home", row.home_team, ht), ("away", row.away_team, at)):
                if k_dt:
                    sched_key = tname if tname in all_schedule else raw_nm
                    schedule = all_schedule.get(sched_key, ())
                    schedule_dates = all_schedule_dates.get(sched_key, ())
                    sched_cutoff = (_parse_iso_dt(str(effective_as_of)) or k_dt) - timedelta(minutes=150)
                    if any(d < k_dt and d <= sched_cutoff for d in schedule_dates):
                        schedule_history_missing = False
                    sched_f[side] = compute_schedule_load(schedule, schedule_dates, k_dt, decision_as_of_dt=sched_cutoff)
                    fifa_rows = fifa_by_team_ssn.get((tname, ssn))
                    if not fifa_rows and (strict_early_1900 or t20_replay is not None):
                        fifa_rows = (
                            fifa_by_team_ssn.get((raw_nm, ssn))
                            or fifa_by_loose_ssn.get((loose_key(raw_nm or ""), ssn))
                            or fifa_by_loose_ssn.get((loose_key(tname or ""), ssn))
                            or ()
                        )
                    fifa_f[side] = fifa_window_features(fifa_rows or (), k_dt,
                                                        effective_as_of if strict_early_1900 or t20_replay is not None else None,
                                                        season_window_ends=fifa_calendar[ssn])

            # 临场首发特征保留主/客原值，按市场物理语义分别投影（离线与在线共用同一算子）。
            live_sides = compute_live_xi_sides(
                forecast_xi, team_recent_xi, team_last_gk, team_last_form, player_hist_stats,
                unavailable_player_ids=missing_eids,
                league=lg, home_team=ht, away_team=at,
            )
            live_xi_missing = not bool(live_sides.get("has_live_xi_mask"))

        # 提取主盘收盘线与双边欧赔（合并 Titan 让角）
        def _mkt_cl(mk: str) -> tuple[float | None, float | None, float | None]:
            cl = (b365.get(mk) or {}).get("closing")
            if isinstance(cl, dict):
                ln = _sf(cl.get("line"))
                if mk == "btts":
                    return (0.5, _sf(cl.get("yes")), _sf(cl.get("no")))
                o1 = _sf(cl.get("home") if ("handicap" in mk or "asian" in mk) else cl.get("over"))
                o2 = _sf(cl.get("away") if ("handicap" in mk or "asian" in mk) else cl.get("under"))
                if ln is not None:
                    return (ln, o1, o2)
            if mk == "corner_asian" and fid in titan_map:
                ln, oh, oa, _, _ = titan_map[fid]
                return (_sf(ln), _sf(oh), _sf(oa))
            return (None, None, None)

        m_ah = _mkt_cl("asian_handicap")
        m_gl = _mkt_cl("goal_line")
        m_ahh = _mkt_cl("asian_handicap_half")
        m_glh = _mkt_cl("goal_line_half")
        m_ca = _mkt_cl("corner_asian")
        m_cl = _mkt_cl("corner_line")
        m_clh = _mkt_cl("corner_line_half")
        m_cda = _mkt_cl("card_asian")
        m_cdl = _mkt_cl("card_line")
        m_btts = _mkt_cl("btts")
        raw_quotes = {
            "goal_line": m_gl, "asian_handicap": m_ah,
            "goal_line_half": m_glh, "asian_handicap_half": m_ahh,
            "corner_line": m_cl, "corner_asian": m_ca,
            "corner_line_half": m_clh, "card_line": m_cdl, "card_asian": m_cda,
        }
        poisson_eff = derive_market_eff_lines(raw_quotes, include_half_corner=True) if use_poisson_kappa else {}

        if not ckpt_only:
            # 1x2 隐含实力概率（仅作强特征，不进下单池）
            cl_1x2 = (b365.get("1x2") or {}).get("closing") or {}
            o1x2_h, o1x2_d, o1x2_a = _sf(cl_1x2.get("home")), _sf(cl_1x2.get("draw")), _sf(cl_1x2.get("away"))
            if o1x2_h and o1x2_d and o1x2_a and min(o1x2_h, o1x2_d, o1x2_a) > 1.0:
                inv_s = 1.0 / o1x2_h + 1.0 / o1x2_d + 1.0 / o1x2_a
                imp_1x2_h = (1.0 / o1x2_h) / inv_s
                imp_1x2_d = (1.0 / o1x2_d) / inv_s
                imp_1x2_a = (1.0 / o1x2_a) / inv_s
                imp_1x2_gap = imp_1x2_h - imp_1x2_a
            else:
                imp_1x2_h, imp_1x2_d, imp_1x2_gap = 0.44, 0.27, 0.15
            missing_1x2 = not (o1x2_h and o1x2_d and o1x2_a and min(o1x2_h, o1x2_d, o1x2_a) > 1.0)

            # 跨市场信号
            ah_eff = poisson_eff.get("asian_handicap") if use_poisson_kappa else effective_line(m_ah[0], m_ah[1], m_ah[2], "asian_handicap", kappas=cur_kappas)
            ca_eff = poisson_eff.get("corner_asian") if use_poisson_kappa else effective_line(m_ca[0], m_ca[1], m_ca[2], "corner_asian", kappas=cur_kappas)
            gl_eff = poisson_eff.get("goal_line") if use_poisson_kappa else effective_line(m_gl[0], m_gl[1], m_gl[2], "goal_line", kappas=cur_kappas)
            cl_eff = poisson_eff.get("corner_line") if use_poisson_kappa else effective_line(m_cl[0], m_cl[1], m_cl[2], "corner_line", kappas=cur_kappas)
            clh_eff = poisson_eff.get("corner_line_half") if use_poisson_kappa else effective_line(m_clh[0], m_clh[1], m_clh[2], "corner_line_half", kappas=cur_kappas)
            xm_hcap_cor = (ca_eff - ah_eff * 2.0) if (ca_eff is not None and ah_eff is not None) else 0.0
            xm_cor_goal = (cl_eff / max(0.5, gl_eff)) if (cl_eff is not None and gl_eff is not None) else 3.8
            xm_half_cor = (clh_eff / max(1.0, cl_eff)) if (clh_eff is not None and cl_eff is not None) else 0.47
            missing_xm_hcap_cor = ca_eff is None or ah_eff is None
            missing_xm_cor_goal = cl_eff is None or gl_eff is None
            missing_xm_half_cor = clh_eff is None or cl_eff is None

        # 匹配实际结果
        ev11_cur = _extract_11v11_metrics(ev_list, hg, ag, hc, ac, hec, aec)
        p_ex = pitch_extra.get(pid)
        mkt_updates: list[tuple[tuple[str, str], tuple[str, float, float, bool]]] = []
        ref_mkt_updates: list[tuple[tuple[str, str, str], float]] = []
        if not ckpt_only:
            played_min = min(team_played_ssn.get((lg, ssn, ht), 0), team_played_ssn.get((lg, ssn, at), 0))
            min_cont = min(cont_w["home"], cont_w["away"])

            # 一场比赛的历史均势/SOS/Pitch 汇总被多个盘口共用，按 goal/corner/card 各算一次。
            match_history = _match_11v11(
                lg, ssn, ht, at, ev11_hist_ssn, team_prev_ssn_style, team_concede_ssn,
            )
            p_h = list(pitch_hist_ssn.get((lg, ssn, ht), ()))
            p_a = list(pitch_hist_ssn.get((lg, ssn, at), ()))
            def _pitch_avg(seq, idx):
                vals = [x[idx] for x in seq if x[idx] is not None and not math.isnan(x[idx])]
                return float(_py_mean(vals)) if vals else np.nan
            ft_h, ft_a = _pitch_avg(p_h, 0), _pitch_avg(p_a, 0)
            bx_h, bx_a = _pitch_avg(p_h, 1), _pitch_avg(p_a, 1)

        # 共用比赛级上下文特征（将在下面按盘口方向映射为有向特征）
        def _emit_pair(
            pool_tag: str,
            mcat: str,
            kind: str,
            market_key: str,
            market_cn: str,
            is_half: int,
            is_star: int,
            line_val: float | None,
            eff_val: float | None,
            o1: float | None,
            o2: float | None,
            hk1: float | None,
            hk2: float | None,
            act_h_or_tot: float | None,
            act_a: float | None = None,
            allow_shift: bool = True,
        ) -> None:
            if line_val is None:
                return
            try:
                ln_dec = Decimal(str(round(float(line_val) * 4.0) / 4.0)).quantize(Decimal("0.00"))
            except Exception:
                return
            if kind == "team_total" and ln_dec <= Decimal("0.00"):
                return
            if act_h_or_tot is None or pd.isna(act_h_or_tot):
                return

            # 计算双边赛果
            if kind == "hcap":
                if act_a is None or pd.isna(act_a):
                    return
                diff = Decimal(str(act_h_or_tot)) - Decimal(str(act_a))
                s_fn = settle_theoretical if is_star else settle
                out_1 = s_fn(diff, -ln_dec, "over")
                out_2 = REV_OUTCOME[out_1] if out_1 else None
                side_1, side_2 = "home", "away"
                act_1, act_2 = float(diff), -float(diff)
                ln_1, ln_2 = float(ln_dec), -float(ln_dec)
                eff_1 = float(eff_val) if (eff_val is not None and pd.notna(eff_val)) else ln_1
                eff_2 = -eff_1
            elif kind == "btts":
                if act_a is None or pd.isna(act_a):
                    return
                both = (act_h_or_tot >= 1) and (act_a >= 1)
                out_1 = "全赢" if both else "全输"
                out_2 = "全输" if both else "全赢"
                side_1, side_2 = "yes", "no"
                act_1 = act_2 = 1.0 if both else 0.0
                ln_1 = ln_2 = 0.5
                eff_1 = de_vig_prob(o1, o2) or 0.5
                eff_2 = 1.0 - eff_1
            else:
                s_fn = settle_theoretical if is_star else settle
                out_1 = s_fn(Decimal(str(act_h_or_tot)), ln_dec, "over")
                out_2 = s_fn(Decimal(str(act_h_or_tot)), ln_dec, "under")
                side_1, side_2 = "over", "under"
                act_1 = act_2 = float(act_h_or_tot)
                ln_1 = ln_2 = float(ln_dec)
                eff_1 = eff_2 = float(eff_val) if eff_val is not None else ln_1

            if not out_1 or not out_2:
                return

            m_hist_key = market_key if kind != "team_total" else f"{mcat}_{'h1' if is_half else 'ft'}_tt"
            # 更新入队（完赛后才能入库）
            # 合成半场让角与 Derived_Star 不能污染全场让角共享的裁判市场桶。
            ref_update = _ref_mkt_update(mature_ref_norm, mcat, kind, out_1, is_star)
            if ref_update is not None:
                ref_mkt_updates.append(ref_update)
            if kind == "hcap":
                if feature_version == "v3":
                    # 每队记录以该队当时比赛视角保存结果、盘口线和实际差值。
                    stamp = (str(k_utc), int(fid))
                    mkt_updates.append(((ht, m_hist_key), (out_1, ln_1, act_1, True, *stamp)))
                    mkt_updates.append(((at, m_hist_key), (out_2, ln_2, act_2, False, *stamp)))
                else:
                    mkt_updates.append(((ht, m_hist_key), (out_1, ln_1, act_1, True)))
                    mkt_updates.append(((at, m_hist_key), (out_1, ln_1, act_1, False)))
            elif kind == "team_total":
                t_focus = ht if market_key.startswith("home_") else at
                mkt_updates.append(((t_focus, m_hist_key), (out_1, ln_1, act_1, market_key.startswith("home_"))))
            else:
                if feature_version == "v3":
                    stamp = (str(k_utc), int(fid))
                    mkt_updates.append(((ht, f"{m_hist_key}:{side_1}"), (out_1, ln_1, act_1, True, *stamp)))
                    mkt_updates.append(((at, f"{m_hist_key}:{side_1}"), (out_1, ln_1, act_1, False, *stamp)))
                    mkt_updates.append(((ht, f"{m_hist_key}:{side_2}"), (out_2, ln_2, act_2, True, *stamp)))
                    mkt_updates.append(((at, f"{m_hist_key}:{side_2}"), (out_2, ln_2, act_2, False, *stamp)))
                else:
                    mkt_updates.append(((ht, f"{m_hist_key}:{side_1}"), (out_1, ln_1, act_1, True)))
                    mkt_updates.append(((at, f"{m_hist_key}:{side_1}"), (out_1, ln_1, act_1, False)))
                    mkt_updates.append(((ht, f"{m_hist_key}:{side_2}"), (out_2, ln_2, act_2, True)))
                    mkt_updates.append(((at, f"{m_hist_key}:{side_2}"), (out_2, ln_2, act_2, False)))

            if ckpt_only:
                return

            # 退 0.25 档（仅真实亚洲盘，不含 BTTS 与 Derived_Star）
            sh_info = [(None, None, None), (None, None, None)]
            if allow_shift and kind in ("total", "hcap") and not is_star:
                if kind == "total":
                    s_ln1 = ln_dec - Decimal("0.25")
                    s_ln2 = ln_dec + Decimal("0.25")
                    if s_ln1 >= Decimal("0.25"):
                        sh_info[0] = (float(s_ln1), estimate_shifted_hk(hk1, market_key, kappas=cur_kappas), settle(Decimal(str(act_h_or_tot)), s_ln1, "over"))
                    sh_info[1] = (float(s_ln2), estimate_shifted_hk(hk2, market_key, kappas=cur_kappas), settle(Decimal(str(act_h_or_tot)), s_ln2, "under"))
                else:
                    s_ln1 = ln_dec + Decimal("0.25")
                    s_ln2 = ln_dec - Decimal("0.25")
                    diff_d = Decimal(str(act_h_or_tot)) - Decimal(str(act_a))
                    sh_info[0] = (float(s_ln1), estimate_shifted_hk(hk1, market_key, kappas=cur_kappas), settle(diff_d, -s_ln1, "over"))
                    sh_info[1] = (float(s_ln2), estimate_shifted_hk(hk2, market_key, kappas=cur_kappas), settle(-diff_d, s_ln2, "over"))

            # 历史状态特征提取（分别针对本市场两侧或主客双方）
            if kind == "hcap":
                h1_raw = mkt_hist_ssn.get((lg, ssn, ht, m_hist_key), [])
                h1_raw, h2_raw = _hcap_history_views(
                    h1_raw, mkt_hist_ssn.get((lg, ssn, at, m_hist_key), []), feature_version
                )
                h1, h2 = h1_raw, h2_raw
                t_dir = (1.0, -1.0)
            elif kind == "team_total":
                is_home_tt = market_key.startswith("home_")
                t_focus = ht if is_home_tt else at
                h_all = mkt_hist_ssn.get((lg, ssn, t_focus, m_hist_key), [])
                h1 = [x for x in h_all]
                h2 = [(REV_OUTCOME[x[0]], x[1], x[2], x[3]) for x in h_all]
                h1_raw, h2_raw = h1, h2
                t_dir = (1.0, -1.0) if is_home_tt else (-1.0, 1.0)
            else:
                h1_raw = mkt_hist_ssn.get((lg, ssn, ht, f"{m_hist_key}:{side_1}"), [])
                h2_raw = mkt_hist_ssn.get((lg, ssn, at, f"{m_hist_key}:{side_1}"), [])
                h1 = (h1_raw + h2_raw)
                if feature_version == "v3":
                    # 双队大小盘历史先按时间、比赛去重，再取近期样本，避免拼接顺序偏向客队。
                    h1 = recent_total_history(h1_raw, h2_raw)
                h2_a = mkt_hist_ssn.get((lg, ssn, ht, f"{m_hist_key}:{side_2}"), [])
                h2_b = mkt_hist_ssn.get((lg, ssn, at, f"{m_hist_key}:{side_2}"), [])
                h2 = h2_a + h2_b
                if feature_version == "v3":
                    h2 = recent_total_history(h2_a, h2_b)
                t_dir = (1.0, 1.0)  # 大小盘主客对称加和，但方向为大(+1) vs 小(-1)

            # 开盘跨庄分歧
            op_vals = multi_open.get(fid, {}).get(market_key, [])
            open_bm_spread = float(_py_std(op_vals)) if len(op_vals) >= 2 else 0.0
            open_line_mean = (sum(op_vals) / len(op_vals)) if op_vals else ln_1
            open_shift = abs(ln_1 - open_line_mean)

            # 11v11、SOS、Pitch 指标沿用每场预聚合结果。
            (ev_h_all, ev_a_all, ev_h_r5, ev_a_r5, late_h, late_a,
             h1_rat_h, h1_rat_a, sos_h, sos_a, has_ev_hist) = match_history[mcat]
            ratio_cat = "goal" if mcat == "goal" else ("corner" if mcat == "corner" else "card")
            def _h1_ratio(team_name: str) -> float:
                h_sum, ft_sum = h1_ratio_state.get((lg, ssn, team_name, ratio_cat), (0.0, 0.0))
                prior_ratio = 0.40 if ratio_cat == "card" else 0.45
                return _bayes_h1_ratio(h_sum, ft_sum, prior_ratio, 8.0)
            home_h1_ratio, away_h1_ratio = _h1_ratio(ht), _h1_ratio(at)

            # 基础面与方向特征计算
            pair_id = f"{fid}_{market_key}"
            for idx_s, (s_tag, out_s, ln_s, eff_s, hk_s, hist_s, sh_t) in enumerate((
                (side_1, out_1, ln_1, eff_1, hk1, h1, sh_info[0]),
                (side_2, out_2, ln_2, eff_2, hk2, h2, sh_info[1]),
            )):
                sgn = 1.0 if idx_s == 0 else -1.0
                seq = [x[0] for x in hist_s]
                n_s = len(seq)
                unb_b = _bayes(sum(1 for r in seq if r in UNB_SET), n_s, 0.55, 6.0)
                win_b = _bayes(sum(1 for r in seq if r in WIN_SET), n_s, 0.48, 6.0)
                ewm_u = _ewm_unit(seq, 4.0)
                r3_u = float(_py_mean([SCORE_UNIT[r] for r in seq[-3:]])) if seq[-3:] else 0.0
                r5_u = float(_py_mean([SCORE_UNIT[r] for r in seq[-5:]])) if seq[-5:] else 0.0
                # v2.4 恢复 V1 核心信号：单边 100% 毒丸标记 + 双边短板保护 (min_r3)
                if kind in ("hcap", "team_total"):
                    is_max100_v = 1.0 if (n_s >= 4 and all(r in UNB_SET for r in seq)) else 0.0
                    r3_min_v = r3_u
                else:
                    s_ha = h1_raw if idx_s == 0 else h2_a
                    s_hb = h2_raw if idx_s == 0 else h2_b
                    f_a100 = len(s_ha) >= 4 and all(x[0] in UNB_SET for x in s_ha)
                    f_b100 = len(s_hb) >= 4 and all(x[0] in UNB_SET for x in s_hb)
                    is_max100_v = 1.0 if (f_a100 or f_b100) else 0.0
                    r3_a_v = float(_py_mean([SCORE_UNIT[x[0]] for x in s_ha[-3:]])) if s_ha else 0.0
                    r3_b_v = float(_py_mean([SCORE_UNIT[x[0]] for x in s_hb[-3:]])) if s_hb else 0.0
                    r3_min_v = min(r3_a_v, r3_b_v) if (s_ha and s_hb) else r3_u
                ha_seq = [x[0] for x in _ha_history(hist_s, kind, market_key, idx_s)]
                ha_w = _bayes(sum(1 for r in ha_seq if r in WIN_SET), len(ha_seq), 0.48, 4.0)
                ha_u = _bayes(sum(1 for r in ha_seq if r in UNB_SET), len(ha_seq), 0.55, 4.0)

                ms_hist = [(x[2] + x[1]) if kind == "hcap" else ((1.0 if s_tag == "over" else -1.0) * (x[2] - x[1])) for x in hist_s]
                m_mean = float(_py_mean(ms_hist)) if ms_hist else 0.0
                m_std = float(_py_std(ms_hist)) if ms_hist else 1.0
                hist_lns = [x[1] for x in hist_s]
                hl_avg = float(_py_mean(hist_lns)) if hist_lns else ln_s
                line_adv = (ln_s - hl_avg) if kind == "hcap" else (sgn * (hl_avg - ln_s))

                tgt = target_market_stats(hist_s, kind, s_tag, ln_s, hist_mean=m_mean,
                                          fallback_unit=ewm_u)

                # 本盘口去水隐含概率倾斜度（刻画庄家对哪侧压水）
                p_main_dv = de_vig_prob(o1, o2)
                mkt_water_skew = ((p_main_dv - 0.5) if idx_s == 0 else (0.5 - p_main_dv)) if p_main_dv is not None else 0.0

                # 11v11 基本面与去水等效盘口残差 + SOS 对手强度校正
                if kind == "hcap":
                    exp_raw, exp_r5, sos_exp, water_edge, ev_edge = _hcap_edges(
                        ev_h_all, ev_a_all, ev_h_r5, ev_a_r5, sos_h, sos_a,
                        ln_s, eff_s, idx_s, bool(is_half), feature_version,
                        home_h1_ratio, away_h1_ratio,
                    )
                    ev_r5_edge = exp_r5 + ln_s
                elif kind == "team_total":
                    is_h_tt = market_key.startswith("home_")
                    base_e = ev_h_all if is_h_tt else ev_a_all
                    base_r5 = ev_h_r5 if is_h_tt else ev_a_r5
                    ratio = (home_h1_ratio if is_h_tt else away_h1_ratio) if is_half and feature_version == "v3" else (0.45 if is_half else 1.0)
                    exp_raw = base_e * ratio
                    exp_r5 = base_r5 * ratio
                    sos_exp = sgn * ((sos_h if is_h_tt else sos_a) * ratio - ln_s)
                    water_edge = sgn * (exp_raw - eff_s)
                    ev_edge = sgn * (exp_raw - ln_s)
                    ev_r5_edge = sgn * (exp_r5 - ln_s)
                else:
                    ratio_h = home_h1_ratio if is_half and feature_version == "v3" else (0.45 if is_half else 1.0)
                    ratio_a = away_h1_ratio if is_half and feature_version == "v3" else (0.45 if is_half else 1.0)
                    exp_raw = ev_h_all * ratio_h + ev_a_all * ratio_a
                    exp_r5 = ev_h_r5 * ratio_h + ev_a_r5 * ratio_a
                    sos_exp = sgn * (sos_h * ratio_h + sos_a * ratio_a - (ln_s if kind == "total" else 2.4))
                    water_edge = sgn * (exp_raw - eff_s) if kind == "total" else (sgn * (eff_s - 0.5))
                    ev_edge = sgn * (exp_raw - ln_s) if kind == "total" else (sgn * (exp_raw - 2.4))
                    ev_r5_edge = sgn * (exp_r5 - ln_s) if kind == "total" else (sgn * (exp_r5 - 2.4))

                # 方向因子: 让球为主(+1)/客(-1)，大小盘为大(+1)/小(-1)
                xg_h = float(state_values["home_slow_xg"]) if pd.notna(state_values.get("home_slow_xg")) else np.nan
                xg_a = float(state_values["away_slow_xg"]) if pd.notna(state_values.get("away_slow_xg")) else np.nan
                xg_r5_h = float(state_values["home_fast_r5_xg"]) if pd.notna(state_values.get("home_fast_r5_xg")) else np.nan
                xg_r5_a = float(state_values["away_fast_r5_xg"]) if pd.notna(state_values.get("away_fast_r5_xg")) else np.nan
                ppda_h = float(state_values["home_fast_r5_ppda"]) if pd.notna(state_values.get("home_fast_r5_ppda")) else np.nan
                ppda_a = float(state_values["away_fast_r5_ppda"]) if pd.notna(state_values.get("away_fast_r5_ppda")) else np.nan
                dir_sign = sgn if kind != "hcap" else (1.0 if idx_s == 0 else -1.0)
                side_features = build_market_side_features(kind, market_key, dir_sign, {
                        "xg_h": xg_h, "xg_a": xg_a,
                        "xg_r5_h": xg_r5_h, "xg_r5_a": xg_r5_a,
                        "ev_h": ev_h_all, "ev_a": ev_a_all,
                        "ppda_h": ppda_h, "ppda_a": ppda_a,
                        "field_tilt_h": ft_h, "field_tilt_a": ft_a,
                        "box_h": bx_h, "box_a": bx_a,
                    })
                h_sign, a_sign = side_features["h_sign"], side_features["a_sign"]
                if strict_early_1900:
                    new_coach = coach_projection(new_coach_w5["home"], new_coach_w5["away"], h_sign, a_sign)
                    continuity = coach_projection(cont_w["home"], cont_w["away"], h_sign, a_sign)
                is_h_tt = kind == "team_total" and market_key.startswith("home_")
                team_dir = dir_sign if is_h_tt else -dir_sign

                has_ref_cards = referee_valid and pd.notna(ref_values.get("ref_eff_cards_bayes"))
                has_ref_r5 = referee_valid and (pd.notna(ref_values.get("ref_cards_r5")) or pd.notna(ref_values.get("ref_eff_cards_bayes")))
                has_ref_fouls = referee_valid and pd.notna(ref_values.get("ref_fouls_bayes"))
                ref_cb = float(ref_values["ref_eff_cards_bayes"]) if has_ref_cards else 4.0
                ref_r5 = float(ref_values["ref_cards_r5"]) if pd.notna(ref_values.get("ref_cards_r5")) else ref_cb
                ref_r10 = float(ref_values["ref_cards_r10"]) if pd.notna(ref_values.get("ref_cards_r10")) else ref_cb
                ref_std = float(ref_values["ref_cards_std"]) if pd.notna(ref_values.get("ref_cards_std")) else 1.8
                ref_red = float(ref_values["ref_red_rate"]) if pd.notna(ref_values.get("ref_red_rate")) else 0.12
                ref_hb = float(ref_values["ref_home_card_bias"]) if pd.notna(ref_values.get("ref_home_card_bias")) else 0.0
                ref_fb = float(ref_values["ref_fouls_bayes"]) if has_ref_fouls else 23.0

                pts_gap = (float(state_values["home_pts"]) - float(state_values["away_pts"])) if st_r is not None else 0.0
                rk_diff = float(state_values["rank_diff"]) if st_r is not None and pd.notna(state_values.get("rank_diff")) else 0.0
                rel_p = (abs(float(state_values["home_gap_rel"])) - abs(float(state_values["away_gap_rel"]))) if st_r is not None else 0.0
                eu_p = (abs(float(state_values["home_gap_euro"])) - abs(float(state_values["away_gap_euro"]))) if st_r is not None else 0.0

                prev_u_h, prev_u_a = _team_prior_values(
                    team_prev_ssn_unit, lg, ht, at, market_key, m_hist_key,
                )
                cond_prior = (
                    ((cont_w["home"] * prev_u_h if is_h_tt else cont_w["away"] * prev_u_a) * dir_sign)
                    if kind == "team_total"
                    else ((cont_w["home"] * prev_u_h + cont_w["away"] * prev_u_a) * 0.5 * dir_sign
                          if kind != "hcap"
                          else (cont_w["home"] * prev_u_h - cont_w["away"] * prev_u_a) * dir_sign)
                )

                frac = abs(ln_s - math.floor(ln_s))
                row_d = {
                    "match_id": fid,
                    "pair_id": pair_id,
                    "season": ssn,
                    "league": lg,
                    "kickoff_utc": k_utc,
                    "label_available_at": ready_at_iso,
                    "season_round": ssn_round,
                    "rel_round": rel_round,
                    "team_played_min": played_min,
                    "home_continuity_w": round(cont_w["home"], 4),
                    "away_continuity_w": round(cont_w["away"], 4),
                    "min_continuity_w": round(min_cont, 4),
                    "pool_tag": pool_tag,
                    "mcat": mcat,
                    "kind": kind,
                    "market": market_cn,
                    "market_key": market_key,
                    "side_tag": s_tag,
                    "is_half": is_half,
                    "is_star": is_star,
                    "line": ln_s,
                    "hist_n": int(n_s),
                    "eff_line": round(eff_s, 4),
                    # S 级事件特征要用完整等效线精度；公开盘口字段继续保留 4 位精度。
                    "_s_tier_eff_line_raw": float(eff_s),
                    "hk_odds": hk_s,
                    "outcome": out_s,
                    "y_win": 1 if out_s in WIN_SET else 0,
                    "y_unb": 1 if out_s in UNB_SET else 0,
                    "y_push": 1 if out_s == "走盘" else 0,
                    "unit": SCORE_UNIT[out_s],
                    "shift_line": sh_t[0],
                    "shift_hk": sh_t[1],
                    "shift_outcome": sh_t[2],
                    "shift_y_win": (1 if sh_t[2] in WIN_SET else 0) if sh_t[2] else np.nan,
                    "shift_y_unb": (1 if sh_t[2] in UNB_SET else 0) if sh_t[2] else np.nan,
                    "shift_y_push": (1 if sh_t[2] == "走盘" else 0) if sh_t[2] else np.nan,
                    "shift_unit": SCORE_UNIT[sh_t[2]] if sh_t[2] else np.nan,
                    # --- V2_EARLY_CORE ---
                    "season_unb_bayes": unb_b,
                    "season_win_bayes": win_b,
                    "ewm_unit_mean": ewm_u,
                    "r3_unit_mean": r3_u,
                    "r5_unit_mean": r5_u,
                    "trend_unit": r3_u - ewm_u,
                    "ha_win_bayes": ha_w,
                    "ha_unb_bayes": ha_u,
                    "cond_unit_prior": cond_prior,
                    "margin_mean": m_mean,
                    "margin_sharpe": m_mean / (m_std + 0.5),
                    "margin_r3": float(_py_mean(ms_hist[-3:])) if ms_hist[-3:] else 0.0,
                    "tgt_margin_mean": tgt["tgt_margin_mean"],
                    "tgt_margin_sharpe": tgt["tgt_margin_sharpe"],
                    "line_adv": line_adv,
                    "tgt_unit_mean": tgt["tgt_unit_mean"],
                    "tgt_vs_hist_gap": tgt["tgt_vs_hist_gap"],
                    "is_int_line": int(abs(frac) < 1e-6),
                    "is_quarter_line": int(abs(frac - 0.25) < 1e-6 or abs(frac - 0.75) < 1e-6),
                    "water_edge_eff": water_edge,
                    "mkt_water_skew": mkt_water_skew,
                    "imp_1x2_h_prob": np.nan if missing_1x2 else dir_sign * imp_1x2_h,
                    "imp_1x2_d_prob": np.nan if missing_1x2 else dir_sign * imp_1x2_d,
                    "imp_1x2_gap": np.nan if missing_1x2 else dir_sign * imp_1x2_gap,
                    "sos_edge_all": sos_exp,
                    "open_bm_spread": open_bm_spread,
                    "open_line_shift_abs": open_shift,
                    "xm_hcap_cor_dir": np.nan if missing_xm_hcap_cor else dir_sign * xm_hcap_cor,
                    "xm_cor_to_goal": np.nan if missing_xm_cor_goal else dir_sign * xm_cor_goal,
                    "xm_half_cor_ratio": np.nan if missing_xm_half_cor else dir_sign * xm_half_cor,
                    "ev11_rate_edge": ev_edge,
                    "ev11_r5_edge": ev_r5_edge,
                    "ev11_h1_ratio_edge": (dir_sign * (h1_rat_h if is_h_tt else h1_rat_a)) if kind == "team_total" else dir_sign * (0.5 * (h1_rat_h + h1_rat_a) if kind != "hcap" else (h1_rat_h - h1_rat_a)),
                    "ev11_late_push_edge": (dir_sign * (late_h if is_h_tt else late_a)) if kind == "team_total" else dir_sign * (late_h + late_a if kind != "hcap" else late_h - late_a),
                    "cond_style_edge": (cont_w["home"] - cont_w["away"]) * team_dir if kind == "team_total" else (cont_w["home"] - cont_w["away"]) * dir_sign,
                    "xg_edge_all": side_features["xg_edge_all"],
                    "xg_edge_r5": side_features["xg_edge_r5"],
                    "luck_overperf": side_features["luck_overperf"],
                    "ppda_edge": side_features["ppda_edge"],
                    "field_tilt_edge": side_features["field_tilt_edge"],
                    "box_touches_edge": side_features["box_touches_edge"],
                    "has_pitch_mask": 1.0 if not math.isnan(side_features["xg_edge_all"]) else 0.0,
                    "has_ev11_mask": 1.0 if has_ev_hist else 0.0,
                    "pts_gap_dir": team_dir * pts_gap if kind == "team_total" else dir_sign * pts_gap,
                    "rank_diff_dir": team_dir * rk_diff if kind == "team_total" else dir_sign * rk_diff,
                    "relegation_pressure_dir": team_dir * rel_p if kind == "team_total" else dir_sign * rel_p,
                    "euro_race_dir": team_dir * eu_p if kind == "team_total" else dir_sign * eu_p,
                    "rest_days_dir": np.nan if schedule_history_missing else h_sign * sched_f["home"][0] + a_sign * sched_f["away"][0],
                    "games_7d_dir": np.nan if schedule_history_missing else h_sign * sched_f["home"][1] + a_sign * sched_f["away"][1],
                    "games_14d_dir": np.nan if schedule_history_missing else h_sign * sched_f["home"][2] + a_sign * sched_f["away"][2],
                    "sandwich_euro_dir": h_sign * sched_f["home"][3] + a_sign * sched_f["away"][3],
                    "fifa_callups_dir": h_sign * fifa_f["home"][0] + a_sign * fifa_f["away"][0],
                    "fifa_starters_dir": h_sign * fifa_f["home"][1] + a_sign * fifa_f["away"][1],
                    "fifa_longhaul_dir": h_sign * fifa_f["home"][2] + a_sign * fifa_f["away"][2],
                    "fifa_mins_dir": h_sign * fifa_f["home"][3] + a_sign * fifa_f["away"][3],
                    "referee_valid": "1" if referee_valid else "0",
                    "ref_cards_bayes": dir_sign * ref_cb if has_ref_cards else np.nan,
                    "ref_cards_r5": dir_sign * ref_r5 if has_ref_r5 else np.nan,
                    "ref_cards_r10": dir_sign * ref_r10,
                    "ref_cards_std": dir_sign * ref_std,
                    "ref_red_rate": dir_sign * ref_red,
                    "ref_home_bias_dir": team_dir * ref_hb if kind == "team_total" else dir_sign * ref_hb,
                    "ref_fouls_bayes": dir_sign * ref_fb if has_ref_fouls else np.nan,
                    "card_ref_inter": (dir_sign * (ref_cb - 4.0)) if mcat == "card" and has_ref_cards else (np.nan if mcat == "card" else 0.0),
                    "is_max100": is_max100_v,
                    "r3_unit_min": r3_min_v,
                    "card_clash_edge": (dir_sign * (ev_h_all + ev_a_all - 4.0) * (ref_cb / 4.0)) if mcat == "card" and has_ref_cards else (np.nan if mcat == "card" else 0.0),
                    "ref_mkt_unit": (sgn * sum(ref_mkt_hist[(ref_norm, mcat, kind)]) / (len(ref_mkt_hist[(ref_norm, mcat, kind)]) + 8.0)) if (ref_norm and ref_mkt_hist.get((ref_norm, mcat, kind))) else 0.0,
                    "new_coach_w5_dir": new_coach if strict_early_1900 else h_sign * new_coach_w5["home"] + a_sign * new_coach_w5["away"],
                    "continuity_w_dir": (continuity if strict_early_1900 else h_sign * cont_w["home"] + a_sign * cont_w["away"])
                    if team_prev_core_xi.get((lg, ht)) or team_prev_core_xi.get((lg, at)) else np.nan,
                    "tm_injury_loss_dir": h_sign * tm_inj["home"] + a_sign * tm_inj["away"],
                    "tm_fresh_injury_dir": h_sign * tm_fresh["home"] + a_sign * tm_fresh["away"],
                    "tm_susp_loss_dir": h_sign * tm_susp["home"] + a_sign * tm_susp["away"],
                    "quote_timing": "closing_proxy",
                    "price_origin": "model_derived" if (is_star == 1 or pool_tag == "Derived_Star") else "observed",
                    "quote_bookmaker": (
                        "model_derived"
                        if (is_star == 1 or pool_tag == "Derived_Star")
                        else (titan_map[fid][3] if m_key == "corner_asian" and fid in titan_map else "Bet365")
                    ),
                    "is_bookmaker_crown": (
                        0.0
                        if (is_star == 1 or pool_tag == "Derived_Star")
                        else (titan_map[fid][4] if m_key == "corner_asian" and fid in titan_map else 0.0)
                    ),
                }
                if (native_live or feature_missing_contract) and not fifa_calendar.get(ssn):
                    for col in EARLY_GUARDED_COLUMNS[:4]:
                        row_d[col] = np.nan
                if strict_early_1900:
                    row_d["six_feature_cutoff_utc"] = pd.Timestamp(strict_clock)
                if feature_version == "v3":
                    row_d.update({
                        "tm_injury_lag1d_dir": h_sign * tm_inj_lag1d["home"] + a_sign * tm_inj_lag1d["away"],
                        "tm_fresh_injury_lag1d_dir": h_sign * tm_fresh_lag1d["home"] + a_sign * tm_fresh_lag1d["away"],
                        "tm_susp_lag1d_dir": h_sign * tm_susp_lag1d["home"] + a_sign * tm_susp_lag1d["away"],
                    })
                # 临场首发特征按市场物理语义投影（让盘差值、单队盘自身、大小盘双队均值）。
                live_side = project_live_xi_features(live_sides, kind, market_key, dir_sign, sgn)
                row_d.update({
                    name: (np.nan if live_xi_missing and name != "has_live_xi_mask" else value)
                    for name, value in live_side.items()
                })
                rows_out.append(row_d)

        # === 展开 21 个市场 ===
        # A. 真盘池 Real_Asian (10 项)
        kappa_updates: list[tuple[str, str, float, float]] = []
        for mcat, kind, m_key, m_cn, is_h, tup, act_1, act_2 in (
            ("goal", "hcap", "asian_handicap", "全场让球", 0, m_ah, hg, ag),
            ("goal", "total", "goal_line", "全场大小球", 0, m_gl, (hg + ag) if None not in (hg, ag) else None, None),
            ("goal", "hcap", "asian_handicap_half", "半场让球", 1, m_ahh, hg_h1, ag_h1),
            ("goal", "total", "goal_line_half", "半场大小球", 1, m_glh, (hg_h1 + ag_h1) if None not in (hg_h1, ag_h1) else None, None),
            ("corner", "hcap", "corner_asian", "全场让角", 0, m_ca, hc, ac),
            ("corner", "total", "corner_line", "全场大小角", 0, m_cl, (hc + ac) if None not in (hc, ac) else None, None),
            ("corner", "total", "corner_line_half", "半场大小角", 1, m_clh, (hc_h1 + ac_h1) if None not in (hc_h1, ac_h1) else None, None),
            ("card", "hcap", "card_asian", "全场让牌", 0, m_cda, hec, aec),
            ("card", "total", "card_line", "全场大小牌", 0, m_cdl, (hec + aec) if None not in (hec, aec) else None, None),
        ):
            ln, o1, o2 = tup
            eff = poisson_eff.get(m_key) if use_poisson_kappa else effective_line(ln, o1, o2, m_key, kappas=cur_kappas)
            _emit_pair("Real_Asian", mcat, kind, m_key, m_cn, is_h, 0, ln, eff, o1, o2, to_hk(o1), to_hk(o2), act_1, act_2, allow_shift=True)
            if use_v32_expanding_kappa and ln is not None:
                p_dv = de_vig_prob(o1, o2)
                if p_dv is not None:
                    if kind == "hcap" and act_1 is not None and act_2 is not None:
                        kappa_updates.append((ssn, m_key, float(p_dv - 0.5), float((act_1 - act_2) + ln)))
                    elif kind == "total" and act_1 is not None:
                        kappa_updates.append((ssn, m_key, float(p_dv - 0.5), float(act_1 - ln)))

        # 第 10 项：半场主让角* (纳入真盘池，带水位估算与安全退 0.25 档)
        h1_c_ln, h1_c_hkh, h1_c_hka = estimate_half_corner_hcap(
            m_ca[0], m_ca[1], m_ca[2], kappas=cur_kappas,
            h_eff_override=poisson_eff.get("corner_asian") if use_poisson_kappa else None,
            total_h1_mean=poisson_eff.get("corner_line_half") if use_poisson_kappa else None,
        )
        if h1_c_ln is not None:
            o1_hc = (1.0 + h1_c_hkh) if h1_c_hkh is not None else None
            o2_hc = (1.0 + h1_c_hka) if h1_c_hka is not None else None
            eff_hc = poisson_eff.get("corner_asian_half") if use_poisson_kappa else effective_line(float(h1_c_ln), o1_hc, o2_hc, "corner_asian_half", kappas=cur_kappas)
            _emit_pair("Real_Asian", "corner", "hcap", "corner_asian_half", "半场主让角*", 1, 1, float(h1_c_ln), eff_hc, o1_hc, o2_hc, h1_c_hkh, h1_c_hka, hc_h1, ac_h1, allow_shift=True)

        # B. BTTS_Pool (1 项)
        if m_btts[0] is not None:
            _emit_pair("BTTS_Pool", "goal", "btts", "btts", "双方进球", 0, 0, 0.5, 0.5, m_btts[1], m_btts[2], to_hk(m_btts[1]), to_hk(m_btts[2]), hg, ag, allow_shift=False)

        # C. Derived_Star (10 项单队推测盘，水位感知去水 + 双泊松理论港水)
        team_quotes = dict(raw_quotes)
        if use_poisson_kappa and h1_c_ln is not None and h1_c_hkh is not None and h1_c_hka is not None:
            team_quotes["corner_asian_half"] = (float(h1_c_ln), 1.0 + h1_c_hkh, 1.0 + h1_c_hka)
        derived_quotes = derive_team_totals(
            team_quotes, include_half_corner=True, kappas=cur_kappas,
        ) or {}
        for mcat_d, is_h, suffix, p_lbl, metric_cn, h_act, a_act in (
            ("goal", 0, "ft", "全场", "进球", hg, ag),
            ("goal", 1, "h1", "半场", "进球", hg_h1, ag_h1),
            ("corner", 0, "ft", "全场", "角球", hc, ac),
            ("corner", 1, "h1", "半场", "角球", hc_h1, ac_h1),
            ("card", 0, "ft", "全场", "牌数", hec, aec),
        ):
            for side_cn, act_s, side in (("主队", h_act, "home"), ("客队", a_act, "away")):
                m_k = f"{side}_{mcat_d}_{suffix}"
                item = derived_quotes.get(m_k)
                if item:
                    t_ln, mu_s, hk_o, hk_u = item
                    _emit_pair("Derived_Star", mcat_d, "team_total", m_k, f"{p_lbl}{side_cn}{metric_cn}*", is_h, 1, t_ln, mu_s, 1.0 + hk_o, 1.0 + hk_u, hk_o, hk_u, act_s, None, allow_shift=False)

        history_buffer.push(int(fid), str(k_utc), {
            "kickoff_utc": str(k_utc),
            "available_at": getattr(row, "available_at", None),
            "actual_end_at": getattr(row, "actual_end_at", None),
            "label_available_at": getattr(row, "label_available_at", None),
            "league": lg,
            "season_norm": ssn,
            "norm_home": ht,
            "norm_away": at,
            "ev11": ev11_cur,
            "h1_ratios": {
                "h_g": (float(hg_h1) / float(hg)) if (hg and hg_h1 is not None and hg > 0) else np.nan,
                "a_g": (float(ag_h1) / float(ag)) if (ag and ag_h1 is not None and ag > 0) else np.nan,
                "h_c": (float(hc_h1) / float(hc)) if (hc and hc_h1 is not None and hc > 0) else np.nan,
                "a_c": (float(ac_h1) / float(ac)) if (ac and ac_h1 is not None and ac > 0) else np.nan,
            },
            "raw_act": {"h_g": hg, "a_g": ag, "h_c": hc, "a_c": ac, "h_k": hec, "a_k": aec},
            "half_act": {"h_g": hg_h1, "a_g": ag_h1, "h_c": hc_h1, "a_c": ac_h1,
                         "h_k": h_k_h1, "a_k": a_k_h1},
            "pitch_ex": p_ex,
            "coach_ids": coach_ids,
            "xi": xi_match,
            "mkt_updates": mkt_updates,
            "ref_mkt_updates": ref_mkt_updates,
            "kappa_updates": kappa_updates,
        })

    print(f"[v2_builder] 阶段耗时：特征时序展开 {time.monotonic() - phase_t:.1f}s；新增行={len(rows_out):,}", flush=True)
    phase_t = time.monotonic()
    if t20_replay is not None:
        if db_stat != _db_stat_fingerprint(db_path):
            raise RuntimeError("SQLite generation changed; do not publish")
        return t20_replay.finalize(pd.DataFrame(rows_out), Path(db_path))
    if not ckpt_only:
        df_new = pd.DataFrame(rows_out)
        if feature_version == "v3" and not strict_early_1900:
            from model.features.v32_new_features import EVENT_EDGE_COLUMNS, compute_event_edge_features

            for frame in (df_existing, df_new):
                if frame is None or frame.empty or all(name in frame for name in EVENT_EDGE_COLUMNS):
                    continue
                # 前缀有三列就原样保留。老产物缺列时用公开等效线补算缺失列。
                event_input = frame.copy()
                if "_s_tier_eff_line_raw" in event_input:
                    event_input["eff_line"] = event_input["_s_tier_eff_line_raw"].fillna(event_input["eff_line"])
                if "fixture_id" in event_input:
                    event_input["match_id"] = event_input["fixture_id"]
                event_cols = compute_event_edge_features(event_input, db_path=Path(db_path), as_of_utc=decision_as_of_utc)
                for name in EVENT_EDGE_COLUMNS:
                    if name not in frame:
                        frame[name] = event_cols[name].to_numpy(dtype=np.float32)
        df = pd.concat([df_existing, df_new], ignore_index=True) if df_existing is not None and not df_new.empty else (
            df_existing if df_existing is not None else df_new
        )
        if not df.empty:
            df = df.sort_values(["kickoff_utc", "match_id", "pair_id"], kind="stable").reset_index(drop=True)
            df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype("int64")
        df = df.drop(columns=["_s_tier_eff_line_raw"], errors="ignore")

    if strict_early_1900 and not df.empty:
        # 这是六列补丁的来源，不是可替代全部特征的第二份完整底表。
        df = df[["match_id", "market_key", "side_tag", "line", "six_feature_cutoff_utc", *EARLY_GUARDED_COLUMNS]]
        if feature_missing_contract:
            df = df.assign(feature_missing_contract=feature_missing_contract)

    # 续算中复用判定时的签名，首次建状态才签完整脊柱。
    if not match_signatures and not spine.empty:
        with closing(open_readonly_db(db_path)) as signature_conn:
            match_signatures = _match_signatures(signature_conn.cursor(), spine)
    if db_stat != _db_stat_fingerprint(db_path):
        raise RuntimeError("构建期间 SQLite 数据代际发生变化，请重新运行")
    state_payload = _capture_rolling_state()
    state_payload.update({
        "ckpt_schema_ver": CKPT_SCHEMA_VER,
        "feature_version": feature_version,
        "db_stat_fingerprint": db_stat,
        "reference_fp": reference_fp,
        "kappa_profile": kappa_profile,
        "kappa_fingerprint": kappa_fingerprint,
        "cutoff_utc": cutoff_utc,
        "decision_as_of_utc": decision_as_of_utc,
        "processed_fids": {np.int64(x) for x in spine["fixture_id"]},
        "match_signatures": match_signatures,
        "fixture_meta": {
            int(row.fixture_id): {"kickoff_utc": str(row.kickoff_utc), "season_norm": str(row.season_norm)}
            for row in spine.itertuples(index=False)
        },
        "season_snapshots": season_snapshots,
    })
    if strict_early_1900:
        state_payload["strict_early_1900"] = True
    if ckpt_only:
        _save_checkpoint(state_payload)
        print(f"[v2_builder] 检查点已更新，耗时 {time.monotonic() - t0:.1f}s -> {ckpt_file}", flush=True)
        return pd.DataFrame()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_parquet = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        df.to_parquet(tmp_parquet, index=False)
        tmp_parquet.replace(out_path)
    finally:
        tmp_parquet.unlink(missing_ok=True)
    print(f"[v2_builder] 阶段耗时：Parquet 原子落盘 {time.monotonic() - phase_t:.1f}s", flush=True)
    _save_checkpoint(state_payload)
    _write_generation_manifest(out_path, ckpt_file, ckpt_dir, reference_fp)

    if df.empty or strict_early_1900:
        return df
    print(
        f"[v2_builder] 完成！总行数={len(df):,} | 场次={df['match_id'].nunique():,} | "
        f"耗时={time.monotonic() - t0:.1f}s -> {out_path}",
        flush=True,
    )
    print("  各池行数:", df.groupby("pool_tag")["match_id"].agg(["count", "nunique"]).to_dict("index"))
    print("  各季场次:", df.groupby("season")["match_id"].nunique().to_dict())
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="构建五大联赛 5 季模型 v2 零泄露统一底表")
    parser.add_argument("--feature-version", choices=("v2", "v3"), default="v2", help="特征版本；V3 使用独立底表与状态文件")
    parser.add_argument("--kappa-profile", choices=("v30", "v31", "v32_expanding", "poisson"), default="v30", help="水位斜率配置；V31/V32/poisson 使用独立检查点")
    parser.add_argument("--out", default=None, help="输出 parquet 路径；默认按特征版本选择独立路径")
    parser.add_argument("--feature-missing-contract", choices=["v4.native_missing.v1"])
    parser.add_argument("--strict-early-1900", action="store_true", help="用新文件构建 19:00 截点的 43F 基座")
    parser.add_argument("--incremental", action="store_true", help="启用检查点增量模式，仅计算新增完赛场次")
    parser.add_argument("--checkpoint-dir", default=str(DEFAULT_CKPT_DIR), help="滚动状态检查点目录")
    parser.add_argument("--ckpt-only", action="store_true", help="只构建滚动状态，不读取或生成 Parquet")
    parser.add_argument("--ckpt-path", type=Path, default=None, help="显式指定滚动检查点文件")
    parser.add_argument("--cutoff-utc", default=None, help="仅构建截至该 UTC 时间的完赛场次，供有边界的历史构建使用")
    args = parser.parse_args()
    kappas = (
        "v32_expanding" if args.kappa_profile == "v32_expanding"
        else "poisson" if args.kappa_profile == "poisson"
        else V31_WATER_KAPPAS if args.kappa_profile == "v31"
        else None
    )
    build_big5_v2_dataset(
        out_path=Path(args.out) if args.out else None, incremental=args.incremental,
        checkpoint_dir=Path(args.checkpoint_dir), cutoff_utc=args.cutoff_utc,
        feature_version=args.feature_version, water_kappas=kappas,
        ckpt_only=args.ckpt_only, ckpt_path=args.ckpt_path, strict_early_1900=args.strict_early_1900,
        feature_missing_contract=args.feature_missing_contract,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
