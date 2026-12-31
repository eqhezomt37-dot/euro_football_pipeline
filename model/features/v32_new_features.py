"""V3.2 四组 S 级新特征严格因果构造器（F09 比分状态 / F14 攻防模型 / F08 跨市场+多庄 / F15 首发事件质量）。

严格防泄漏红线：
  1. 全流程只读主库（mode=ro），零写入 data/europe_football.sqlite3；
  2. 所有历史滚动统计（比分状态率、攻防参数、跨市场回归、球员首发概率与贡献）
     均严格满足 history_ready_at (kickoff_utc + 150min) <= target_kickoff_utc；
  3. 多庄分歧严格仅使用 fixture_odds_multi 的 opening 开盘报价，绝不读取 closing/inplay；
  4. 所有输出特征均按合同方向定向，严格兼容反对称 pair_diff 变换。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np
import pandas as pd

from model.pipelines.paths import DATASETS_DIR, PROJECT_ROOT

_CODE_DIR = str(PROJECT_ROOT / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from core.common import BIG5_LEAGUES, FIVEDOLLAR_LEAGUES, normalize_season, open_readonly_db
from core.team_lookup import load_display_names, loose_key, name_key, resolve_team, translate_name
from model.features.context_align import align_tm_espn_players
from model.features.history_buffer import compute_ready_at
from model.features.match_spine import event_history_digest
from model.features.v2_loaders import _load_espn_lineups, _select_tm_market_value

# 统一候选行连接主键，避免在线推理链路耦合任何离线研究脚本。
KEY = ["match_id", "market_key", "side_tag", "line"]
EVENT_EDGE_COLUMNS = ("state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge")

DB_PATH = PROJECT_ROOT / "data" / "europe_football.sqlite3"
_EVENT_EDGE_CACHE_PATH = PROJECT_ROOT / "data" / "runtime" / "cache" / "v32_event_edges_state.joblib"

DEFAULT_EARLY = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
DEFAULT_LIVE = DATASETS_DIR / "big5_v32_live_t20_dataset.parquet"
DEFAULT_EARLY_OUT = DATASETS_DIR / "big5_v32_s_tier_early_cols.parquet"
DEFAULT_LIVE_OUT = DATASETS_DIR / "big5_v32_s_tier_live_cols.parquet"
BUFFER_SEC = 150 * 60
_LG_ID_TO_NAME = {str(v): k for k, v in FIVEDOLLAR_LEAGUES.items()}


def _team_ref_hash() -> str:
    """对球队对照表与别名表求摘要，表变更时事件特征缓存自动失效重建。"""
    h = hashlib.sha256()
    for rel in ("data/reference/球队对照.csv", "data/reference/球队别名.csv"):
        p = PROJECT_ROOT / rel
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


def _canonical_team_key(lg_str: str, raw_id: object, raw_name: object, disp: tuple) -> str:
    """将上游 5Dollar 球队映射为稳定规范主键，避免上游改号导致同一球队历史裂桶。"""
    _, ids, aliases = disp
    lg_name = _LG_ID_TO_NAME.get(lg_str)
    s_id = str(raw_id or "").strip()
    if s_id:
        matched = ids.get(("5Dollar", s_id), set())
        if len(matched) == 1:
            return next(iter(matched))
    s_name = str(raw_name or "").strip()
    if s_name and lg_name:
        tid = resolve_team(aliases, lg_name, s_name)
        if tid:
            return tid
    if s_name:
        cn = translate_name(s_name, league=lg_name) or s_name
        return f"CN:{lg_str}:{name_key(cn) or cn}"
    return s_id


def _sf(v: object) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _dir_sign(kind: pd.Series, side_tag: pd.Series) -> np.ndarray:
    """盘口方向符号：总盘/单队盘 over=+1/under=-1，让盘 home=+1/away=-1。"""
    s = side_tag.astype(str).str.lower()
    pos = s.isin(("over", "home", "yes")).to_numpy()
    return np.where(pos, 1.0, -1.0)


def _hcap_event_edge(exp_v: float, eff: float, sg: float) -> float:
    """让盘 eff 已按主客侧带方向，只对期望净胜球乘合同方向。"""
    return sg * exp_v + eff


def parse_match_score_states(
    events: list[dict] | None,
    hg: int | None,
    ag: int | None,
    hc: int | None,
    ac: int | None,
    hy: int | None,
    ay: int | None,
    hr: int | None,
    ar: int | None,
    *, strict_event_stream: bool = False,
) -> dict[str, object]:
    """将单场分钟级事件流拆分为 11v11 下「领先/平局/落后」三态时长与事件产出。

    返回值中 home_t / away_t 为 [lead_min, draw_min, trail_min]，
    home_ev / away_ev 为 {goal/corner/card: [lead, draw, trail]}。
    """
    zero = {
        "valid": False, "valid_categories": (),
        "home_t": [0.0, 0.0, 0.0],
        "away_t": [0.0, 0.0, 0.0],
        "home_ev": {"goal": [0.0, 0.0, 0.0], "corner": [0.0, 0.0, 0.0], "card": [0.0, 0.0, 0.0]},
        "away_ev": {"goal": [0.0, 0.0, 0.0], "corner": [0.0, 0.0, 0.0], "card": [0.0, 0.0, 0.0]},
    }
    if not events:
        return zero

    first_red: int | None = None
    counts = Counter()
    yellows, second_yellows = set(), set()
    cleaned: list[tuple[int, int, str, str, int]] = []  # (minute, order_prio, team, cat, pts)
    for ev in events:
        if not isinstance(ev, dict):
            continue
        m = ev.get("minute")
        t = ev.get("team")
        et = ev.get("type")
        if not isinstance(et, str) or not isinstance(m, (int, float)) or not math.isfinite(m) or t not in ("home", "away"):
            continue
        if m > 90:
            continue
        mi = max(0, int(m))
        if strict_event_stream:
            counts[t, et] += 1
            slot = (t, mi, str(ev.get("player_id") or ev.get("player_name") or ev.get("player") or ""))
            if et == "yellow_card":
                yellows.add(slot)
            elif (et in ("second_yellow", "yellow_red", "yellowred")
                  or (et == "red_card" and ev.get("card_subtype") in ("second_yellow", "yellow_red", "yellowred", "second_yellow_red"))):
                second_yellows.add(slot)
        if et in ("red_card", "second_yellow", "yellow_red", "yellowred"):
            first_red = mi if first_red is None else min(first_red, mi)
            pts = 1 if et != "red_card" else 2
            cleaned.append((mi, 2, t, "card", pts))
        elif et == "goal":
            cleaned.append((mi, 1, t, "goal", 1))
        elif et == "corner":
            cleaned.append((mi, 0, t, "corner", 1))
        elif et == "yellow_card":
            cleaned.append((mi, 0, t, "card", 1))

    eq_end = float(first_red) if first_red is not None else 90.0
    if eq_end <= 0.0:
        return zero

    categories = ["goal", "corner", "card"]
    if (hr or 0) + (ar or 0) > 0 and first_red is None:
        return zero  # 11v11 截点未知，三类的暴露分钟都不可信。
    if strict_event_stream:
        # 对账整场，包括红牌之后的事件。总数相同也不能让主客互换蒙混过关。
        if any(official is not None and counts[side, "goal"] != official
               for side, official in (("home", hg), ("away", ag))):
            return zero
        # 第二黄若已有同人同分钟的显式黄牌，不再重复计算。
        for side, _, _ in second_yellows - yellows:
            counts[side, "yellow_card"] += 1
        for category, event, totals in (("corner", "corner", (hc, ac)), ("card", "yellow_card", (hy, ay))):
            if any(official is None or counts[side, event] != official
                   for side, official in zip(("home", "away"), totals)):
                categories.remove(category)
    else:
        # 保留冻结 V3.4 / 老 V4 的合量校验和角球全场剔除策略。
        official_goals = (hg or 0) + (ag or 0)
        event_goals = sum(1 for _, _, _, cat, _ in cleaned if cat == "goal")
        if hg is not None and ag is not None and official_goals > 0 and event_goals != official_goals:
            return zero
        ev_corners = sum(1 for _, _, _, cat, _ in cleaned if cat == "corner")
        off_corners = (hc or 0) + (ac or 0)
        if first_red is None and off_corners >= 4 and (ev_corners == 0 or off_corners - ev_corners >= max(3, int(off_corners * 0.35))):
            return zero

    cleaned = [x for x in cleaned if x[0] <= eq_end]
    cleaned.sort(key=lambda x: (x[0], x[1]))

    h_t = [0.0, 0.0, 0.0]  # lead, draw, trail
    h_ev = {"goal": [0.0, 0.0, 0.0], "corner": [0.0, 0.0, 0.0], "card": [0.0, 0.0, 0.0]}
    a_ev = {"goal": [0.0, 0.0, 0.0], "corner": [0.0, 0.0, 0.0], "card": [0.0, 0.0, 0.0]}

    cur_min = 0.0
    sh, sa = 0, 0

    def _state_idx(h_score: int, a_score: int) -> int:
        return 0 if h_score > a_score else (1 if h_score == a_score else 2)

    for mi, _, side, cat, pts in cleaned:
        if cat not in categories:
            continue  # 不将无完整性证据的事件作为真实零或部分计数进入状态。
        st_h = _state_idx(sh, sa)
        st_a = 2 - st_h
        if mi > cur_min:
            h_t[st_h] += float(mi) - cur_min
            cur_min = float(mi)
        if side == "home":
            h_ev[cat][st_h] += float(pts)
        else:
            a_ev[cat][st_a] += float(pts)
        if cat == "goal":
            if side == "home":
                sh += 1
            else:
                sa += 1

    if eq_end > cur_min:
        h_t[_state_idx(sh, sa)] += eq_end - cur_min

    return {
        "valid": True, "valid_categories": tuple(categories),
        "home_t": h_t,
        "away_t": [h_t[2], h_t[1], h_t[0]],
        "home_ev": h_ev,
        "away_ev": a_ev,
    }


def _fit_attack_defense_params(
    records: list[tuple[int, int, int, float, float, float]],
    n_teams: int,
    n_leagues: int,
    l2: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """闭式加权 Ridge 求解双向攻防对数期望模型：
    log(y_H + 0.5) = mu_l + eta_l + alpha_H + beta_A
    log(y_A + 0.5) = mu_l + alpha_A + beta_H
    """
    n_rec = len(records)
    if n_rec < 30 or n_teams == 0:
        return np.zeros(n_leagues), np.zeros(n_leagues), np.zeros(n_teams), np.zeros(n_teams)
    dim = 2 * n_leagues + 2 * n_teams
    G = np.zeros((dim, dim), dtype=np.float64)
    rhs = np.zeros(dim, dtype=np.float64)
    # 稀疏行累加到 Gram 矩阵（仅 3~4 个非零项/行，比构稠密矩阵快 20 倍且零内存开销）。
    for lg_i, h_i, a_i, yh, ya, w in records:
        if math.isfinite(yh) and yh >= 0.0:
            th = math.log(yh + 0.5)
            idx = (lg_i, n_leagues + lg_i, 2 * n_leagues + h_i, 2 * n_leagues + n_teams + a_i)
            for p in idx:
                rhs[p] += w * th
                for q in idx:
                    G[p, q] += w
        if math.isfinite(ya) and ya >= 0.0:
            ta = math.log(ya + 0.5)
            idx = (lg_i, 2 * n_leagues + a_i, 2 * n_leagues + n_teams + h_i)
            for p in idx:
                rhs[p] += w * ta
                for q in idx:
                    G[p, q] += w

    # 联赛基准弱正则，球队攻防强正则收缩防小样本过拟合。
    for i in range(2 * n_leagues):
        G[i, i] += 1.0
    for i in range(2 * n_leagues, dim):
        G[i, i] += float(l2)
    try:
        sol = np.linalg.solve(G, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(G, rhs, rcond=None)[0]
    mu = sol[:n_leagues]
    eta = sol[n_leagues : 2 * n_leagues]
    alpha = sol[2 * n_leagues : 2 * n_leagues + n_teams]
    beta = sol[2 * n_leagues + n_teams :]
    return mu, eta, alpha, beta


def _extract_opening_multi(odds_json: str) -> dict[str, tuple[float | None, float | None, float | None]]:
    """严格仅提取开盘 opening 赔率，绝不碰 closing / inplay。"""
    out: dict[str, tuple[float | None, float | None, float | None]] = {}
    if not odds_json:
        return out
    try:
        obj = json.loads(odds_json)
    except (TypeError, ValueError):
        return out
    if not isinstance(obj, dict):
        return out
    op1 = (obj.get("1x2") or {}).get("opening")
    if isinstance(op1, dict):
        oh, od, oa = _sf(op1.get("home")), _sf(op1.get("draw")), _sf(op1.get("away"))
        if oh and od and oa and oh > 1.0 and od > 1.0 and oa > 1.0:
            s = 1.0 / oh + 1.0 / od + 1.0 / oa
            out["1x2"] = (1.0 / oh / s, 1.0 / od / s, 1.0 / oa / s)
    for mk, k1, k2 in (
        ("asian_handicap", "home", "away"),
        ("goal_line", "over", "under"),
        ("corner_line", "over", "under"),
    ):
        op = (obj.get(mk) or {}).get("opening")
        if isinstance(op, dict):
            ln, o1, o2 = _sf(op.get("line")), _sf(op.get(k1)), _sf(op.get(k2))
            if ln is not None and o1 and o2 and o1 > 1.0 and o2 > 1.0:
                p1 = (1.0 / o1) / (1.0 / o1 + 1.0 / o2)
                out[mk] = (ln, p1, 1.0 - p1)
    return out


def _frozen_f14(raw: bytes) -> dict:
    """调用方传 Stage-1 已验签的原字节；不从文件、旧缓存或在线数据另取参数。"""
    from infrastructure.contracts import STRESS_SEASON, _parse_json

    if not isinstance(raw, bytes):
        raise ValueError("frozen F14 requires verified bytes")
    doc = _parse_json(raw)
    p = doc.get("parameters")
    fields = {"schema_ver", "cutoff_utc", "cutoff_ns", "max_ready_ns", "l2", "half_life_days",
              "buffer_sec", "lg_to_i", "tm_to_i", "params_by_cat", "team_name_to_id"}
    optional_meta = {"max_ready_utc", "sample_counts", "fit_fixture_count",
                     "source_code_commit", "v32_new_features_sha256"}
    if set(doc) != {"fit_cutoff_utc", "parameters"} or not isinstance(p, dict) or not (fields <= set(p) <= fields | optional_meta):
        raise ValueError("invalid frozen F14 schema")

    def utc_ns(value):
        if not isinstance(value, str):
            raise ValueError("explicit UTC F14 cutoff required")
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.utcoffset() != timezone.utc.utcoffset(dt):
            raise ValueError("explicit UTC F14 cutoff required")
        return pd.Timestamp(value).value

    def finite(x):
        try:
            return type(x) in (float, int) and math.isfinite(x)
        except OverflowError:
            return False

    fit_ns = utc_ns(doc["fit_cutoff_utc"])
    cut_ns = utc_ns(p["cutoff_utc"])
    exposure_ns = pd.Timestamp(f"{STRESS_SEASON[:4]}-07-01T00:00Z").value
    # 兼容闭区间 fit_cutoff_utc (23:59:59Z) 与次日整点半开 cutoff_utc (00:00:00Z)，仍拒收任何亚秒漂移。
    cutoff_aligned = cut_ns == fit_ns or (cut_ns - fit_ns == 1_000_000_000 and cut_ns % 86_400_000_000_000 == 0)
    if (p["schema_ver"] != "f14_dev_frozen_v1" or type(p["cutoff_ns"]) is not int or p["cutoff_ns"] != cut_ns
            or type(p["max_ready_ns"]) is not int or not 0 < p["max_ready_ns"] <= fit_ns
            or not cutoff_aligned
            or fit_ns >= exposure_ns or cut_ns > exposure_ns
            or any(not finite(p[k]) or p[k] < 0 for k in ("l2", "half_life_days", "buffer_sec"))
            or p["half_life_days"] == 0):
        raise ValueError("invalid frozen F14 version, fit clock or settings")
    aliases = p["team_name_to_id"]
    if not isinstance(aliases, dict) or any(
        not name.strip() or not ((type(tid) is int and tid >= 0) or (isinstance(tid, str) and tid.strip()))
        for name, tid in aliases.items()
    ):
        raise ValueError("invalid frozen F14 team identity map")
    for index in (p["lg_to_i"], p["tm_to_i"]):
        if (not isinstance(index, dict) or not index or any(not k.strip() or type(i) is not int for k, i in index.items())
                or set(index.values()) != set(range(len(index)))):
            raise ValueError("invalid frozen F14 index")
    cats = p["params_by_cat"]
    if not isinstance(cats, dict) or set(cats) != {"goal", "corner", "card"}:
        raise ValueError("invalid frozen F14 categories")
    sizes = [len(p["lg_to_i"])] * 2 + [len(p["tm_to_i"])] * 2
    for vectors in cats.values():
        if (not isinstance(vectors, list) or len(vectors) != 4 or
            any(not isinstance(v, list) or len(v) != n or not all(map(finite, v)) for v, n in zip(vectors, sizes))):
            raise ValueError("invalid frozen F14 dimensions or values")
    return p


def _frozen_team_index(p: dict, league: str, canonical: str, raw_id: object, name: object) -> int | None:
    if (pd.isna(raw_id) or not str(raw_id).strip()) and (pd.isna(name) or not str(name).strip()):
        raise ValueError("missing frozen F14 team identity")
    index, aliases = p["tm_to_i"], p["team_name_to_id"]
    for identity in (canonical, raw_id):
        if identity is not None and str(identity) in index:
            return index[str(identity)]
    # 优先联赛限定名；兼容冻结资产中唯一的直接队名。新队仍为零攻防偏置。
    name = str(name or "").strip()
    for key in (f"{league}|{name}", name):
        if name and key in aliases:
            return index.get(str(aliases[key]))
    return None


def build_s_tier_features(
    dataset_path: Path | pd.DataFrame,
    out_path: Path | None = None,
    *,
    db_path: Path = DB_PATH,
    include_live_xi: bool = False,
    as_of_utc: object | dict[int, object] | None = None,
    event_edge_only: bool | None = None,
    addon_features: bool = False,
    frozen_f14_bytes: bytes | None = None,
    s_tier_dtype: str = "float32",
    _use_edge_cache: bool = True,
    strict_event_stream: bool = False,
) -> Path | pd.DataFrame:
    """严格因果构造 S 级旁路特征；离线可按 match_id 传入各场决策时点。"""
    if s_tier_dtype not in ("float32", "float64"):
        raise ValueError("s_tier_dtype must be float32 or float64")
    frozen = _frozen_f14(frozen_f14_bytes) if frozen_f14_bytes is not None else None
    # 不指定时旧调用仍产出完整投影；冻结调用只计算有冻结参数/动态状态合同的事件特征。
    if event_edge_only is None:
        event_edge_only = frozen is not None
    if frozen is not None and not event_edge_only:
        raise ValueError("frozen F14 requires event_edge_only; no online fitting of F08")
    # 使用球队对照/别名表的稳定规范主键聚合历史，表变更时旧缓存自动失效。
    alias_hash = _team_ref_hash()
    disp = load_display_names()
    key_cache: dict[tuple[str, str, str], str] = {}

    def _canon(lg_str: str, raw_id: object, raw_name: object) -> str:
        k = (lg_str, str(raw_id or ""), str(raw_name or ""))
        res = key_cache.get(k)
        if res is None:
            res = _canonical_team_key(lg_str, raw_id, raw_name, disp)
            key_cache[k] = res
        return res

    full_projection = not event_edge_only or addon_features
    t0 = time.perf_counter()
    cols_need = [
        "match_id", "league", "kickoff_utc",
        "mcat", "kind", "market_key", "side_tag", "is_half", "line", "eff_line",
        "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
    ]
    ready_cols = ["available_at", "actual_end_at", "label_available_at"]
    # 在线和离线共享同一组公式；在线直接传当前批次行表，避免临时写 Parquet。
    if isinstance(dataset_path, pd.DataFrame):
        missing = [c for c in cols_need if c not in dataset_path.columns]
        if missing:
            raise ValueError(f"在线 S 级特征输入缺少字段: {missing}")
        cols_read = cols_need + [c for c in ready_cols if c in dataset_path.columns]
        df = dataset_path.loc[:, cols_read].copy()
    else:
        try:
            import pyarrow.parquet as pq
            parquet_cols = set(pq.read_schema(dataset_path).names)
        except (ImportError, OSError, ValueError):
            parquet_cols = set()
        cols_read = cols_need + [c for c in ready_cols if c in parquet_cols]
        df = pd.read_parquet(dataset_path, columns=cols_read, use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    if frozen is not None and not df.empty:
        if as_of_utc is None or (isinstance(as_of_utc, dict) and not set(df["match_id"]).issubset(as_of_utc)):
            raise ValueError("explicit as-of required for each frozen F14 target")
        clocks = as_of_utc.values() if isinstance(as_of_utc, dict) else (as_of_utc,)
        if any(pd.isna(pd.Timestamp(t)) or pd.Timestamp(t).tzinfo is None for t in clocks):
            raise ValueError("timezone-aware as-of required for frozen F14")
    as_of_ts = None
    as_of_sec = None
    as_of_by_match: dict[int, int] | None = None
    if isinstance(as_of_utc, dict):
        # 离线历史训练按每场真实决策时点截断；在线批次仍沿用单一 as_of_utc。
        as_of_by_match = {}
        for match_id, value in as_of_utc.items():
            match_ts = pd.Timestamp(value)
            match_ts = match_ts.tz_localize("UTC") if match_ts.tzinfo is None else match_ts.tz_convert("UTC")
            as_of_by_match[int(match_id)] = match_ts.value
    elif as_of_utc is not None:
        as_of_ts = pd.Timestamp(as_of_utc)
        as_of_ts = as_of_ts.tz_localize("UTC") if as_of_ts.tzinfo is None else as_of_ts.tz_convert("UTC")
        as_of_sec = as_of_ts.value
    mids = sorted(df["match_id"].unique().tolist())
    mid_set = set(mids)
    # 决策时点默认是每场 kickoff；as_of 参数按单场或整批覆盖。
    decision_by_match: dict[int, int] = {}
    ready_meta_by_match: dict[int, dict[str, object]] = {}
    target_meta = df.drop_duplicates("match_id").set_index("match_id")
    for fid in mids:
        row = target_meta.loc[fid]
        kickoff = pd.Timestamp(row["kickoff_utc"])
        kickoff = kickoff.tz_localize("UTC") if kickoff.tzinfo is None else kickoff.tz_convert("UTC")
        override = (as_of_by_match or {}).get(fid, as_of_sec)
        # 重放接口是赛前特征，晚到的调用也不能采纳目标本场赛果。
        decision_by_match[fid] = min(override, kickoff.value) if override is not None else kickoff.value
        ready_meta_by_match[fid] = {c: row[c] for c in ready_cols if c in df.columns}

    # 1. 只读拉取主库所需的全部历史完赛场次、事件流、多庄开盘与阵容映射
    db_file = Path(db_path)
    is_large_db = db_file.stat().st_size >= 1024 * 1024
    cache_path = (_EVENT_EDGE_CACHE_PATH.with_name("v4_f09_category_state.joblib")
                  if strict_event_stream else _EVENT_EDGE_CACHE_PATH)
    cache_version = 3 if strict_event_stream else 2
    can_use_edge_cache = (
        frozen is None and _use_edge_cache
        and event_edge_only
        and not include_live_xi
        and is_large_db
        and len(mid_set) <= 50
        and not any(any(pd.notna(v) for v in meta.values()) for meta in ready_meta_by_match.values())
    )
    min_decision_ns = min(decision_by_match.values(), default=0)
    if frozen is not None and decision_by_match and frozen["cutoff_ns"] >= min_decision_ns:
        raise ValueError("frozen F14 must precede every decision")
    edge_cache_hit = None
    target_league_ids: set[str] = {str(FIVEDOLLAR_LEAGUES[league]) for league in BIG5_LEAGUES}
    conn = open_readonly_db(db_file)
    try:
        cur = conn.cursor()
        # 先按主键点查目标场次所属联赛（直走 INTEGER PRIMARY KEY，不套 CAST），再把 league_id 下推到全表查询。
        target_ids_int = sorted(mid_set)
        for i in range(0, len(target_ids_int), 900):
            batch = target_ids_int[i : i + 900]
            marks = ",".join("?" for _ in batch)
            target_league_ids.update(
                str(r[0]) for r in cur.execute(
                    f"SELECT DISTINCT league_id FROM fixtures WHERE fixture_id IN ({marks})",
                    tuple(batch),
                ).fetchall() if r[0] is not None
            )
        target_leagues_key = tuple(sorted(target_league_ids))

        # 线上临场小批次：优先尝试只读复用当日已构建的 F09 球队三态与 F14 月度攻防参数（毫秒级返回）。
        # 历史输入发生变化时重新构建，实时盘口及首发仍在每波独立读取。
        if can_use_edge_cache:
            db_stat = event_history_digest(conn)
        if can_use_edge_cache and cache_path.is_file():
            import joblib
            try:
                cached = joblib.load(cache_path)
                if (
                    isinstance(cached, dict)
                    and cached.get("schema_ver") == cache_version
                    and cached.get("alias_hash") == alias_hash
                    and cached.get("db_path") == str(db_file.resolve())
                    and cached.get("db_stat") == db_stat
                    and cached.get("target_leagues") == target_leagues_key
                    and min_decision_ns >= int(cached.get("max_ready_ns", 1 << 62))
                ):
                    edge_cache_hit = cached
            except Exception:
                edge_cache_hit = None

        # 目标场次元数据（兼容尚未完赛或全部样本）
        target_fix: dict[int, dict] = {}
        frozen_team_inputs = {}
        all_fix: list[dict] = []
        # 维护历史 (league_id, 队名/规范队名/松散键) -> team_id，供未进 fixtures 表的在线未开赛场次精准对齐。
        team_name_to_id: dict[tuple[str, str], str] = dict(edge_cache_hit["team_name_to_id"]) if edge_cache_hit else {}
        if edge_cache_hit is None:
            # 即使上游把完赛时间向前修正，也不能让历史赛果提前进入特征。
            prior_kickoff = {}
            if cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fixture_revisions'").fetchone():
                for fid, old_ko in cur.execute(
                    "SELECT fixture_id, old_kickoff FROM fixture_revisions WHERE old_kickoff IS NOT NULL"
                ):
                    prior_kickoff[fid] = max(prior_kickoff.get(fid, 0), pd.Timestamp(old_ko).value)
            available_cols = {row[1] for row in cur.execute("PRAGMA table_info(fixtures)")}
            ready_db_cols = [key for key in ready_cols if key in available_cols]
            ready_sql = "".join(f", {key}" for key in ready_db_cols)
            lg_params = tuple(int(x) if x.isdigit() else x for x in target_leagues_key)
            lg_marks = ",".join("?" for _ in lg_params)
            fix_rows = cur.execute(
                "SELECT fixture_id, league_id, kickoff_utc, season, home_id, home_team, away_id, away_team, "
                "home_goals, away_goals, home_corners, away_corners, home_yellows, away_yellows, home_reds, away_reds"
                f"{ready_sql} FROM fixtures WHERE status IN ('finished','complete','completed','FT','完赛') "
                f"AND league_id IN ({lg_marks}) ORDER BY kickoff_utc ASC",
                lg_params,
            ).fetchall()
            name_cache: dict[str, tuple[str, str]] = {}
            for r in fix_rows:
                if not str(r[0]).isdigit():
                    continue
                fid = int(r[0])
                ko_ts = pd.Timestamp(r[2])
                if ko_ts.tzinfo is None:
                    ko_ts = ko_ts.tz_localize("UTC")
                else:
                    ko_ts = ko_ts.tz_convert("UTC")
                ready_ns = max(ko_ts.value, prior_kickoff.get(fid, 0)) + BUFFER_SEC * 10**9
                db_ready = {key: value for key, value in zip(ready_db_cols, r[16:], strict=True) if value is not None}
                for ready_meta in (db_ready, ready_meta_by_match.get(fid)):
                    if ready_meta and any(pd.notna(value) for value in ready_meta.values()):
                        ready_ns = max(ready_ns, compute_ready_at(ko_ts, **ready_meta).value)
                lg_str = str(r[1])
                hid_c = _canon(lg_str, r[4], r[5])
                aid_c = _canon(lg_str, r[6], r[7])
                rec = {
                    "fid": fid, "lg": lg_str, "ko_sec": int(ko_ts.timestamp()),
                    "ready_ns": ready_ns, "finished": True,
                    "month": ko_ts.strftime("%Y-%m"), "season": normalize_season(str(r[3] or "")),
                    "hid": hid_c, "aid": aid_c,
                    "hg": _sf(r[8]), "ag": _sf(r[9]), "hc": _sf(r[10]), "ac": _sf(r[11]),
                    "hk": (_sf(r[12]) or 0.0) + 2.0 * (_sf(r[14]) or 0.0) if r[12] is not None else None,
                    "ak": (_sf(r[13]) or 0.0) + 2.0 * (_sf(r[15]) or 0.0) if r[13] is not None else None,
                    "hy": r[12], "ay": r[13], "hr": r[14], "ar": r[15],
                }
                all_fix.append(rec)
                for tid, raw_name in ((hid_c, r[5]), (aid_c, r[7])):
                    if raw_name:
                        s_name = str(raw_name).strip()
                        cached_n = name_cache.get(s_name)
                        if cached_n is None:
                            t_name = translate_name(s_name) or s_name
                            cached_n = (t_name, loose_key(t_name))
                            name_cache[s_name] = cached_n
                        t_name, lk = cached_n
                        team_name_to_id[(lg_str, s_name)] = tid
                        team_name_to_id[(lg_str, t_name)] = tid
                        team_name_to_id[(lg_str, lk)] = tid
                if fid in mid_set:
                    target_fix[fid] = rec
                    if frozen is not None:
                        frozen_team_inputs[fid] = (r[4], r[5], r[6], r[7])

        # 补充未在 finished 中（或走缓存快路径时）的目标场次
        missing_fids = mid_set - set(target_fix.keys())
        if missing_fids:
            marks = ",".join("?" for _ in missing_fids)
            for r in cur.execute(
                f"SELECT fixture_id, league_id, kickoff_utc, season, home_id, home_team, away_id, away_team "
                f"FROM fixtures WHERE fixture_id IN ({marks})", tuple(missing_fids)
            ).fetchall():
                fid = int(r[0])
                lg_str = str(r[1])
                ko_ts = pd.Timestamp(r[2])
                ko_ts = ko_ts.tz_localize("UTC") if ko_ts.tzinfo is None else ko_ts.tz_convert("UTC")
                target_fix[fid] = {
                    "fid": fid, "lg": lg_str, "ko_sec": int(ko_ts.timestamp()),
                    "ready_ns": ko_ts.value + BUFFER_SEC * 10**9, "finished": False,
                    "month": ko_ts.strftime("%Y-%m"), "season": normalize_season(str(r[3] or "")),
                    "hid": _canon(lg_str, r[4], r[5]), "aid": _canon(lg_str, r[6], r[7]),
                    "hg": None, "ag": None, "hc": None, "ac": None, "hk": None, "ak": None,
                }
                if frozen is not None:
                    frozen_team_inputs[fid] = (r[4], r[5], r[6], r[7])
                if edge_cache_hit is None:
                    # 将未完赛目标插入决策时点：只投影特征，不吸收目标赛果。
                    target_timeline = dict(target_fix[fid])
                    all_fix.append(target_timeline)
        # 在线未开赛比赛可能只存在于 upcoming_fixtures/odds_snapshots 尚未写入 fixtures；
        # 直接使用在线传入的 league / home_team / away_team / kickoff_utc 映射历史 team_id 注入决策时点。
        still_missing = mid_set - set(target_fix.keys())
        if still_missing and isinstance(dataset_path, pd.DataFrame) and {"home_team", "away_team"}.issubset(dataset_path.columns):
            meta_df = dataset_path.loc[:, ["match_id", "league", "kickoff_utc", "home_team", "away_team"]].copy()
            meta_df["match_id"] = pd.to_numeric(meta_df["match_id"], errors="coerce").astype("Int64")
            meta_df = meta_df.dropna(subset=["match_id"]).drop_duplicates("match_id")
            for row in meta_df.itertuples(index=False):
                fid = int(row.match_id)
                if fid not in still_missing:
                    continue
                lg_name = str(row.league or "").strip()
                lg_id = str(FIVEDOLLAR_LEAGUES.get(lg_name, lg_name))
                ko_ts = pd.Timestamp(row.kickoff_utc)
                ko_ts = ko_ts.tz_localize("UTC") if ko_ts.tzinfo is None else ko_ts.tz_convert("UTC")
                def _resolve_tid(name_val: object) -> str:
                    s_name = str(name_val or "").strip()
                    t_name = translate_name(s_name, league=lg_name) or s_name
                    return (
                        team_name_to_id.get((lg_id, s_name))
                        or team_name_to_id.get((lg_id, t_name))
                        or team_name_to_id.get((lg_id, loose_key(t_name)))
                        or _canon(lg_id, None, s_name)
                    )
                yr = ko_ts.year if ko_ts.month >= 7 else ko_ts.year - 1
                target_fix[fid] = {
                    "fid": fid, "lg": lg_id, "ko_sec": int(ko_ts.timestamp()),
                    "ready_ns": ko_ts.value + BUFFER_SEC * 10**9, "finished": False,
                    "month": ko_ts.strftime("%Y-%m"), "season": normalize_season(f"{yr}-{str(yr + 1)[-2:]}"),
                    "hid": _resolve_tid(row.home_team), "aid": _resolve_tid(row.away_team),
                    "hg": None, "ag": None, "hc": None, "ac": None, "hk": None, "ak": None,
                }
                target_timeline = dict(target_fix[fid])
                all_fix.append(target_timeline)
                if frozen is not None:
                    frozen_team_inputs[fid] = (None, row.home_team, None, row.away_team)
        if frozen is not None and mid_set != target_fix.keys():
            raise ValueError("missing frozen S-tier target fixture identity")
        all_fix.sort(key=lambda item: (item["ko_sec"], item["fid"]))

        # 读取所有相关场次的分钟级事件流（供 F09 使用；命中只读缓存时完全跳过 7,676 场 JSON 解析）
        upper_cutoff = max(decision_by_match.values(), default=-1)
        ev_map: dict[int, list[dict]] = {}
        if edge_cache_hit is None:
            rel_fids = [x["fid"] for x in all_fix
                        if not event_edge_only or (x["finished"] and x["ready_ns"] <= upper_cutoff)]
            for i in range(0, len(rel_fids), 900):
                batch = rel_fids[i : i + 900]
                marks = ",".join("?" for _ in batch)
                for fid_s, ej in cur.execute(f"SELECT fixture_id, events_json FROM fixture_events WHERE fixture_id IN ({marks})", tuple(batch)):
                    if ej:
                        try:
                            ev_map[int(fid_s)] = json.loads(ej)
                        except (TypeError, ValueError):
                            pass

        # F08 多庄分歧需要额外盘口数据；三项事件特征模式严格只读赛果与事件表。
        pin_open: dict[int, dict] = {}
        b365_open: dict[int, dict] = {}
        if full_projection:
            target_str = [str(m) for m in mids]
            stamp_col = "fetched_at" if as_of_sec is not None else "NULL"
            for i in range(0, len(target_str), 900):
                batch = target_str[i : i + 900]
                marks = ",".join("?" for _ in batch)
                for fid_s, bm, oj, fetched in cur.execute(
                    f"SELECT fixture_id, bookmaker, odds_json, {stamp_col} FROM fixture_odds_multi "
                    f"WHERE bookmaker IN ('pinnacle','bet365') AND fixture_id IN ({marks})", batch
                ):
                    # 在线回放只允许使用该时刻已落库的开盘。历史逐场实验仍按原开盘合同。
                    if as_of_sec is not None and (not fetched or pd.Timestamp(fetched).value > as_of_sec):
                        continue
                    parsed = _extract_opening_multi(oj)
                    if bm == "pinnacle":
                        pin_open[int(fid_s)] = parsed
                    else:
                        b365_open[int(fid_s)] = parsed

        # 若需临盘 F15，读取 match_links -> ESPN 首发与 TM 身价表
        espn_lineups: dict[str, dict] = {}
        fid_to_espn: dict[int, str] = {}
        tm_val_by_player: dict[str, list[tuple[str, float]]] = defaultdict(list)
        espn_to_tm: dict[str, str] = {}
        if include_live_xi:
            for ml_mid, eid, api_id, dup_ids in cur.execute("SELECT match_id, espn_id, api_id, duplicate_api_ids FROM match_links"):
                if not eid:
                    continue
                for raw_id in (api_id, ml_mid):
                    if raw_id and str(raw_id).isdigit():
                        fid_to_espn[int(raw_id)] = str(eid)
                if dup_ids:
                    for part in str(dup_ids).split(","):
                        part = part.strip()
                        if part.isdigit():
                            fid_to_espn[int(part)] = str(eid)
            for wf_id, w_eid in cur.execute("SELECT fixture_id, espn_id FROM web_odds_5d WHERE espn_id IS NOT NULL"):
                if wf_id and str(wf_id).isdigit() and w_eid and int(wf_id) not in fid_to_espn:
                    fid_to_espn[int(wf_id)] = str(w_eid).strip()
            all_eids = {fid_to_espn[x["fid"]] for x in all_fix if x["fid"] in fid_to_espn}
            if all_eids:
                espn_lineups = _load_espn_lineups(cur, all_eids)
            tm_season_max: dict[tuple[str, int], float] = {}
            for tmid, ssn_v, mv in cur.execute(
                "SELECT tm_player_id, season, market_value_eur FROM tm_player_roster "
                "WHERE tm_player_id IS NOT NULL AND season IS NOT NULL AND market_value_eur IS NOT NULL"
            ):
                try:
                    k = (str(tmid), int(str(normalize_season(ssn_v))[:4]))
                    tm_season_max[k] = max(tm_season_max.get(k, float("-inf")), float(mv))
                except (TypeError, ValueError):
                    continue
            for (pid, yr), val in tm_season_max.items():
                tm_val_by_player[pid].append((str(yr), val))
            for vals in tm_val_by_player.values():
                vals.sort(key=lambda x: x[0])
            links_df = align_tm_espn_players(db_path=db_path)
            if not links_df.empty:
                for r in links_df.itertuples(index=False):
                    if r.espn_athlete_id and r.tm_player_id:
                        espn_to_tm[str(r.espn_athlete_id)] = str(r.tm_player_id)
    finally:
        conn.close()

    print(f"[v32_new_features] 主库读取完成 ({len(all_fix):,}场历史, {len(pin_open):,}场多庄, {time.perf_counter()-t0:.1f}s)", flush=True)

    # 2. 构造 F09（比分状态三态产出率，严格按 kickoff_utc 因果滚动）
    # 联赛三态先验（每 90 分钟默认率：[lead, draw, trail]）
    prior_rates = {
        "goal": np.array([1.25, 1.35, 1.50], dtype=np.float64),
        "corner": np.array([4.20, 5.10, 6.40], dtype=np.float64),
        "card": np.array([1.95, 1.90, 2.35], dtype=np.float64),
    }
    kappa_min = 270.0  # 约 3 场先验暴露时间
    team_t: dict[str | tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=np.float64))
    team_ev: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=np.float64))

    # 预先把目标场次的 1x2 隐含概率拉成 match_id 映射（仅赛前可得）
    m_1x2 = df.groupby("match_id", sort=False)[["imp_1x2_h_prob", "imp_1x2_d_prob"]].first()
    p_h_map = m_1x2["imp_1x2_h_prob"].to_dict()
    p_d_map = m_1x2["imp_1x2_d_prob"].to_dict()
    f09_match: dict[int, dict[str, tuple[float, float, float, float]]] = {}  # fid -> {mcat: (lam_h, lam_a, shift_h, shift_a)}
    targets_by_decision = sorted(
        ((decision_by_match[fid], fid) for fid in mids if fid in target_fix),
        key=lambda item: (item[0], item[1]),
    )
    if edge_cache_hit is not None:
        for k, v in edge_cache_hit["team_t"].items():
            team_t[k] = v
        for k, v in edge_cache_hit["team_ev"].items():
            team_ev[k] = v
        matured_hist = []
    else:
        # 历史赛果与目标决策分两条时间轴，避免开球排序把尚未成熟的数据提前冲入。
        matured_hist = []
        for rec in all_fix:
            if event_edge_only and (not rec["finished"] or rec["ready_ns"] > upper_cutoff):
                continue
            rec["_st"] = parse_match_score_states(
                ev_map.get(rec["fid"]), rec["hg"], rec["ag"], rec["hc"], rec["ac"],
                rec.get("hy"), rec.get("ay"), rec.get("hr"), rec.get("ar"),
                strict_event_stream=strict_event_stream,
            )
            if rec["finished"] and rec["_st"]["valid"]:
                matured_hist.append(rec)
        matured_hist.sort(key=lambda item: (item["ready_ns"], item["ko_sec"], item["fid"]))
    hist_i = 0
    for decision_ns, fid in targets_by_decision:
        while hist_i < len(matured_hist) and matured_hist[hist_i]["ready_ns"] <= decision_ns:
            prev = matured_hist[hist_i]
            hist_i += 1
            st = prev["_st"]
            if not strict_event_stream:
                team_t[prev["hid"]] += st["home_t"]
                team_t[prev["aid"]] += st["away_t"]
            for cat in st["valid_categories"]:
                if strict_event_stream:
                    team_t[(prev["hid"], cat)] += st["home_t"]
                    team_t[(prev["aid"], cat)] += st["away_t"]
                team_ev[(prev["hid"], cat)] += np.asarray(st["home_ev"][cat], dtype=np.float64)
                team_ev[(prev["aid"], cat)] += np.asarray(st["away_ev"][cat], dtype=np.float64)

        if fid in mid_set:
            rec = target_fix[fid]
            ph = float(p_h_map.get(fid, 0.42)) if np.isfinite(p_h_map.get(fid, np.nan)) else 0.42
            pd_ = float(p_d_map.get(fid, 0.27)) if np.isfinite(p_d_map.get(fid, np.nan)) else 0.27
            pa = max(0.05, 1.0 - ph - pd_)
            # 赛前预期处于平局/领先/落后状态的时间比例（开场 0-0 必有平局基线）。
            w_draw = float(np.clip(0.25 + 0.45 * pd_, 0.25, 0.55))
            w_h_lead = (1.0 - w_draw) * (ph / max(ph + pa, 1e-6))
            w_h_trail = (1.0 - w_draw) * (pa / max(ph + pa, 1e-6))
            wh = np.array([w_h_lead, w_draw, w_h_trail], dtype=np.float64)
            wa = np.array([w_h_trail, w_draw, w_h_lead], dtype=np.float64)

            out_m: dict[str, tuple[float, float, float, float]] = {}
            for cat in ("goal", "corner", "card"):
                th_vec = team_t[(rec["hid"], cat) if strict_event_stream else rec["hid"]]
                ta_vec = team_t[(rec["aid"], cat) if strict_event_stream else rec["aid"]]
                th_sum, ta_sum = float(np.sum(th_vec)), float(np.sum(ta_vec))
                pr = prior_rates[cat]
                rh = (team_ev[(rec["hid"], cat)] * 90.0 + kappa_min * pr) / (th_vec + kappa_min)
                ra = (team_ev[(rec["aid"], cat)] * 90.0 + kappa_min * pr) / (ta_vec + kappa_min)
                lam_h = float(np.dot(wh, rh))
                lam_a = float(np.dot(wa, ra))
                # 与未区分比分状态的普通均值对比，剥离纯粹的“比分状态调整偏移量”。
                base_h = float((np.sum(team_ev[(rec["hid"], cat)]) * 90.0 + 3.0 * kappa_min * np.mean(pr)) / (th_sum + 3.0 * kappa_min))
                base_a = float((np.sum(team_ev[(rec["aid"], cat)]) * 90.0 + 3.0 * kappa_min * np.mean(pr)) / (ta_sum + 3.0 * kappa_min))
                out_m[cat] = (lam_h, lam_a, lam_h - base_h, lam_a - base_a)
            f09_match[fid] = out_m

    # 3. 构造 F14（严格按月因果拟合攻防双向对数期望模型）
    f14_match: dict[int, dict[str, tuple[float, float, float, float]]] = {}  # fid -> {cat: (lam_h, lam_a, alpha_diff, beta_sum)}
    cat_keys = {"goal": ("hg", "ag"), "corner": ("hc", "ac"), "card": ("hk", "ak")}
    fit_cache: dict[int, tuple[
        dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        dict[str, int], dict[str, int],
    ]] = dict(edge_cache_hit["f14_by_cutoff"]) if edge_cache_hit else {}
    month_starts = {month: pd.Timestamp(f"{month}-01T00:00:00Z").value
                    for month in {r["month"] for r in target_fix.values()}}
    # 命中缓存时若本波跨越了缓存未涵盖的新月截止点，安全回退为无缓存重算以保严格一致性。
    if edge_cache_hit is not None:
        needed_cutoffs = {min(month_starts[target_fix[fid]["month"]], dec_ns) for dec_ns, fid in targets_by_decision}
        if not needed_cutoffs.issubset(fit_cache.keys()):
            return build_s_tier_features(
                dataset_path, out_path, db_path=db_path, include_live_xi=include_live_xi,
                as_of_utc=as_of_utc, event_edge_only=event_edge_only, addon_features=addon_features,
                s_tier_dtype=s_tier_dtype, _use_edge_cache=False, strict_event_stream=strict_event_stream,
            )
    for decision_ns, fid in targets_by_decision:
        r = target_fix[fid]
        # 月初冻结口径仍有效，跨月 T-20 只可向前收紧训练截止时间。
        cutoff_ns = min(month_starts[r["month"]], decision_ns)
        cached = ((frozen["params_by_cat"], frozen["lg_to_i"], frozen["tm_to_i"])
                  if frozen is not None else fit_cache.get(cutoff_ns))
        if cached is None:
            hist_recs = [item for item in all_fix if item["finished"] and item["ready_ns"] <= cutoff_ns]
            params_by_cat = {}
            if len(hist_recs) >= 100:
                leagues_hist = sorted({item["lg"] for item in hist_recs})
                lg_to_i = {league: i for i, league in enumerate(leagues_hist)}
                teams_hist = sorted({item["hid"] for item in hist_recs} | {item["aid"] for item in hist_recs})
                tm_to_i = {team: i for i, team in enumerate(teams_hist)}
                for cat, (kh, ka) in cat_keys.items():
                    # 按距目标决策时点的时间做轻度指数衰减（半衰期 ~440 天）。
                    fit_rows = []
                    for item in hist_recs:
                        yh, ya = item[kh], item[ka]
                        if yh is None or ya is None:
                            continue
                        age_days = max(0.0, (cutoff_ns / 10**9 - item["ko_sec"]) / 86400.0)
                        w = 0.5 ** (age_days / 440.0)
                        fit_rows.append((lg_to_i[item["lg"]], tm_to_i[item["hid"]], tm_to_i[item["aid"]], float(yh), float(ya), w))
                    params_by_cat[cat] = _fit_attack_defense_params(fit_rows, len(teams_hist), len(leagues_hist), l2=12.0)
                cached = (params_by_cat, lg_to_i, tm_to_i)
            else:
                cached = ({}, {}, {})
            fit_cache[cutoff_ns] = cached
        params_by_cat, lg_to_i, tm_to_i = cached
        if not params_by_cat:
            continue
        li = lg_to_i.get(r["lg"])
        hi = tm_to_i.get(r["hid"])
        ai = tm_to_i.get(r["aid"])
        if frozen is not None:
            hid, home, aid, away = frozen_team_inputs[fid]
            # 待开赛行的 F09 可按当前历史识别队名；F14 只用冻结身份/规范 ID。
            hi = _frozen_team_index(frozen, r["lg"], _canon(r["lg"], hid, home), hid, home)
            ai = _frozen_team_index(frozen, r["lg"], _canon(r["lg"], aid, away), aid, away)
        m_out: dict[str, tuple[float, float, float, float]] = {}
        for cat in ("goal", "corner", "card"):
            mu, eta, alpha, beta = params_by_cat[cat]
            league_mu = float(mu[li]) if li is not None else 0.0
            league_home_mu = float(mu[li] + eta[li]) if li is not None else 0.0
            ah = float(alpha[hi]) if hi is not None else 0.0
            aa = float(alpha[ai]) if ai is not None else 0.0
            bh = float(beta[hi]) if hi is not None else 0.0
            ba = float(beta[ai]) if ai is not None else 0.0
            try:
                lam_h = max(0.05, math.exp(league_home_mu + ah + ba) - 0.5)
                lam_a = max(0.05, math.exp(league_mu + aa + bh) - 0.5)
            except OverflowError as exc:
                if frozen is None:
                    raise
                raise ValueError("invalid frozen F14 projection overflow") from exc
            m_out[cat] = (lam_h, lam_a, ah - aa, ba + bh)
            if frozen is not None and not all(map(math.isfinite, m_out[cat])):
                raise ValueError("non-finite frozen F14 projection")
        f14_match[fid] = m_out

    # 若本次为大库临场冷构建且所有目标决策均晚于全部已完赛历史，原子落盘轻量状态供同日后续临场波次秒读。
    if can_use_edge_cache and edge_cache_hit is None and all_fix:
        finished_ready = [item["ready_ns"] for item in all_fix if item["finished"]]
        max_ready_ns = max(finished_ready, default=0)
        if max_ready_ns and min_decision_ns >= max_ready_ns and hist_i == len(matured_hist):
            import joblib
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_path.with_name(f".{cache_path.stem}.{os.getpid()}.tmp")
                joblib.dump({
                    "schema_ver": cache_version,
                    "alias_hash": alias_hash,
                    "db_path": str(db_file.resolve()),
                    "db_stat": db_stat,
                    "target_leagues": target_leagues_key,
                    "max_ready_ns": max_ready_ns,
                    "team_name_to_id": team_name_to_id,
                    "team_t": dict(team_t),
                    "team_ev": dict(team_ev),
                    "f14_by_cutoff": fit_cache,
                }, tmp)
                os.replace(tmp, cache_path)
            except OSError:
                pass

    # 4. 构造 F15（临盘真实首发身价完整度 + 意外首发对球/角/牌事件质量残差）
    f15_match: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
    if include_live_xi:
        # 严格按时间因果滚动统计：每队近 10 场每名球员首发概率 + 每名球员历史在场时球队每场球/角/牌贡献与个人吃牌。
        team_hist_n: dict[str, int] = defaultdict(int)
        team_player_starts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        team_base_mv: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=10))
        player_n: dict[str, int] = defaultdict(int)
        player_g: dict[str, float] = defaultdict(float)
        player_c: dict[str, float] = defaultdict(float)
        player_k: dict[str, float] = defaultdict(float)
        xi_pending: deque[tuple[int, dict]] = deque()

        for rec in all_fix:
            ko_s = rec["ko_sec"]
            while xi_pending and xi_pending[0][0] <= ko_s:
                _, prev = xi_pending.popleft()
                pl = prev.get("_xi")
                if not pl:
                    continue
                for side_k, tid_k, gk_k, ck_k, kk_k in (
                    ("home", "hid", "hg", "hc", "hk"),
                    ("away", "aid", "ag", "ac", "ak"),
                ):
                    starters = list(pl.get(side_k, {}).get("starters") or [])
                    if len(starters) < 7:
                        continue
                    t_id = prev[tid_k]
                    team_hist_n[t_id] += 1
                    mv_sum = 0.0
                    p_stats = pl.get(side_k, {}).get("p_stats") or {}
                    tg = float(prev[gk_k]) if prev[gk_k] is not None else np.nan
                    tc = float(prev[ck_k]) if prev[ck_k] is not None else np.nan
                    tk = float(prev[kk_k]) if prev[kk_k] is not None else np.nan
                    for aid in starters:
                        aid_s = str(aid)
                        team_player_starts[t_id][aid_s] += 1
                        tmid = espn_to_tm.get(aid_s)
                        if tmid:
                            mv_sum += _select_tm_market_value(tm_val_by_player.get(tmid, ()), prev["season"])
                        player_n[aid_s] += 1
                        if math.isfinite(tg):
                            player_g[aid_s] += tg
                        if math.isfinite(tc):
                            player_c[aid_s] += tc
                        st_p = p_stats.get(aid_s)
                        p_cards = float(st_p[1]) if isinstance(st_p, (tuple, list)) and len(st_p) >= 2 and st_p[1] is not None else 0.0
                        if math.isfinite(tk):
                            player_k[aid_s] += 0.5 * p_cards + 0.1 * tk
                    if mv_sum > 0.0:
                        team_base_mv[t_id].append(mv_sum)

            fid = rec["fid"]
            eid = fid_to_espn.get(fid)
            xi_obj = espn_lineups.get(eid) if eid else None
            if fid in mid_set and xi_obj:
                side_vals = []
                for side_k, tid_k in (("home", "hid"), ("away", "aid")):
                    starters = {str(a) for a in (xi_obj.get(side_k, {}).get("starters") or [])}
                    t_id = rec[tid_k]
                    n_t = team_hist_n[t_id]
                    if len(starters) < 7 or n_t < 3:
                        side_vals.append((0.0, 0.0, 0.0, 0.0))
                        continue
                    # 1) 实际首发身价 vs 常备主力身价对数比
                    cur_mv = 0.0
                    for aid_s in starters:
                        tmid = espn_to_tm.get(aid_s)
                        if tmid:
                            cur_mv += _select_tm_market_value(tm_val_by_player.get(tmid, ()), rec["season"])
                    base_mv_list = team_base_mv.get(t_id)
                    if cur_mv > 0.0 and base_mv_list:
                        mv_ratio = math.log((cur_mv + 1e6) / (float(np.mean(base_mv_list)) + 1e6))
                    else:
                        mv_ratio = 0.0
                    # 2) 意外首发 / 意外缺阵的事件质量残差 sum((I_actual - pi_exp) * v_j)
                    pool_players = set(team_player_starts[t_id].keys()) | starters
                    imp_g = imp_c = imp_k = 0.0
                    for aid_s in pool_players:
                        pi_exp = min(1.0, team_player_starts[t_id].get(aid_s, 0) / float(n_t))
                        i_act = 1.0 if aid_s in starters else 0.0
                        surprise = i_act - pi_exp
                        if abs(surprise) < 0.08:
                            continue
                        pn = player_n[aid_s]
                        # 强收缩至中性先验，避免小样本球员噪声。
                        vg = (player_g[aid_s] + 8.0 * 1.35) / (pn + 8.0) - 1.35
                        vc = (player_c[aid_s] + 8.0 * 5.00) / (pn + 8.0) - 5.00
                        vk = (player_k[aid_s] + 8.0 * 0.30) / (pn + 8.0) - 0.30
                        imp_g += surprise * vg
                        imp_c += surprise * vc
                        imp_k += surprise * vk
                    side_vals.append((mv_ratio, imp_g, imp_c, imp_k))
                f15_match[fid] = (*side_vals[0], *side_vals[1])

            rec["_xi"] = xi_obj
            xi_pending.append((ko_s + BUFFER_SEC, rec))

    # S-only 在线计算只消费 F09/F14；跳过完整的 F08 pivot 与回归。
    if event_edge_only:
        xm_cor_resid = xm_card_resid = xm_gh_resid = xm_ch_resid = {}
        # 扩展模型需要开盘分歧，沿用上面已经按决策时刻过滤的报价。
    else:
        # 5. 构造 F08 跨市场条件定价残差（按月因果拟合合理角球/半场等效线）
        piv = (
            df.loc[df["side_tag"].isin(("over", "home"))]
            .drop_duplicates(["match_id", "market_key"])
            .pivot(index="match_id", columns="market_key", values="eff_line")
        )
        m_meta = df.groupby("match_id", sort=False)[["kickoff_utc", "league", "imp_1x2_d_prob", "imp_1x2_gap"]].first()
        m_meta["month"] = pd.to_datetime(m_meta["kickoff_utc"], utc=True).dt.strftime("%Y-%m")
        m_meta["ko_sec"] = (pd.to_datetime(m_meta["kickoff_utc"], utc=True).astype("int64") // 10**9)
        for mk in ("goal_line", "asian_handicap", "corner_line", "card_line", "goal_line_half", "corner_line_half"):
            m_meta[mk] = piv[mk] if mk in piv.columns else np.nan

        lg_dummies = pd.get_dummies(m_meta["league"].astype(str), dtype=float)
        base_xm_X = pd.concat([
            m_meta[["goal_line", "asian_handicap", "imp_1x2_d_prob", "imp_1x2_gap"]].fillna(0.0),
            lg_dummies,
        ], axis=1)
        base_xm_X["const"] = 1.0
        X_xm_mat = base_xm_X.to_numpy(dtype=np.float64)
        ko_xm = m_meta["ko_sec"].to_numpy(dtype=np.int64)
        mo_xm = m_meta["month"].astype(str).to_numpy()

        def _causal_xm_resid(target_col: str, extra_col: str | None = None) -> dict[int, float]:
            y = pd.to_numeric(m_meta[target_col], errors="coerce").to_numpy(dtype=np.float64)
            X_use = np.column_stack([X_xm_mat, pd.to_numeric(m_meta[extra_col], errors="coerce").fillna(0.0).to_numpy()]) if extra_col else X_xm_mat
            res_arr = np.zeros(len(m_meta), dtype=np.float64)
            for mo in sorted(set(mo_xm)):
                va_m = (mo_xm == mo) & np.isfinite(y)
                if not np.any(va_m):
                    continue
                cut = int(pd.Timestamp(f"{mo}-01T00:00:00Z").timestamp())
                tr_m = (ko_xm + BUFFER_SEC <= cut) & np.isfinite(y)
                if tr_m.sum() < 120:
                    continue
                Xt, yt = X_use[tr_m], y[tr_m]
                G = Xt.T @ Xt
                G.flat[:: G.shape[0] + 1] += 25.0
                w = np.linalg.solve(G, Xt.T @ yt)
                pred_tr = Xt @ w
                sd = max(float(np.std(yt - pred_tr)), 0.15)
                pred_va = X_use[va_m] @ w
                res_arr[va_m] = np.clip((y[va_m] - pred_va) / sd, -3.5, 3.5)
            return dict(zip(m_meta.index.astype(np.int64), res_arr))

        xm_cor_resid = _causal_xm_resid("corner_line")
        xm_card_resid = _causal_xm_resid("card_line")
        xm_gh_resid = _causal_xm_resid("goal_line_half", extra_col="goal_line")
        xm_ch_resid = _causal_xm_resid("corner_line_half", extra_col="corner_line")

    # 6. 向量化映射到 31 万行合同粒度（严格按合同方向定向）
    n = len(df)
    mid_arr = df["match_id"].to_numpy(np.int64)
    mcat_arr = df["mcat"].astype(str).to_numpy()
    kind_arr = df["kind"].astype(str).to_numpy()
    mk_arr = df["market_key"].astype(str).to_numpy()
    half_arr = df["is_half"].astype(bool).to_numpy()
    eff_arr = pd.to_numeric(df["eff_line"], errors="coerce").to_numpy(np.float64)
    dsign = _dir_sign(df["kind"], df["side_tag"])

    state_adj_event_edge = np.zeros(n, dtype=np.float32)
    state_adj_corner_shift = np.zeros(n, dtype=np.float32)
    ad_event_edge = np.zeros(n, dtype=np.float32)
    if full_projection:
        ad_attack_diff = np.zeros(n, dtype=np.float32)
        ad_defense_allow_edge = np.zeros(n, dtype=np.float32)
        xm_cond_resid_z = np.zeros(n, dtype=np.float32)
        xm_half_cond_resid_z = np.zeros(n, dtype=np.float32)
        pin_prob_diff = np.zeros(n, dtype=np.float32)
        pin_line_diff = np.zeros(n, dtype=np.float32)

    live_mv_dir = np.zeros(n, dtype=np.float32)
    live_g_imp = np.zeros(n, dtype=np.float32)
    live_c_imp = np.zeros(n, dtype=np.float32)
    live_k_imp = np.zeros(n, dtype=np.float32)

    half_scale_map = {"goal": 0.45, "corner": 0.47, "card": 0.42}

    for i in range(n):
        fid = int(mid_arr[i])
        mc = mcat_arr[i]
        kd = kind_arr[i]
        mk = mk_arr[i]
        ish = bool(half_arr[i])
        eff = eff_arr[i]
        sg = dsign[i]
        h_scale = half_scale_map.get(mc, 0.45) if ish else 1.0
        is_home_tt = mk.startswith("home_")
        is_away_tt = mk.startswith("away_")

        if frozen is not None and (mc not in cat_keys or not math.isfinite(eff)
                                  or kd not in ("hcap", "total", "team_total")
                                  or (kd == "team_total" and not (is_home_tt or is_away_tt))):
            raise ValueError(f"missing or invalid frozen S-tier projection input for fixture {fid}")
        # F09 比分状态期望投影
        f9 = f09_match.get(fid)
        if f9 and mc in f9 and math.isfinite(eff):
            lh, la, sh_, sa_ = f9[mc]
            if kd == "total":
                exp_v = (lh + la) * h_scale
                shift_v = (sh_ + sa_) * h_scale
                edge = (exp_v - eff) * sg
            elif kd == "hcap":
                # 亚盘 line 为主队让球（如 -0.5），主赢需 (H - A) + eff > 0
                exp_v = (lh - la) * h_scale
                shift_v = (sh_ - sa_) * h_scale
                edge = _hcap_event_edge(exp_v, eff, sg)
            elif is_home_tt:
                exp_v = lh * h_scale
                shift_v = sh_ * h_scale
                edge = (exp_v - eff) * sg
            else:
                exp_v = la * h_scale
                shift_v = sa_ * h_scale
                edge = (exp_v - eff) * sg
            state_adj_event_edge[i] = float(np.clip(edge, -4.0, 4.0))
            state_adj_corner_shift[i] = float(np.clip(shift_v * sg, -3.0, 3.0))

        # F14 攻防双向期望投影
        f14 = f14_match.get(fid)
        if f14 and mc in f14 and math.isfinite(eff):
            lh, la, a_diff, b_sum = f14[mc]
            if kd == "total":
                edge14 = ((lh + la) * h_scale - eff) * sg
                if full_projection:
                    ad_attack_diff[i] = float((lh + la) * h_scale * sg)
                    ad_defense_allow_edge[i] = float(b_sum * sg)
            elif kd == "hcap":
                edge14 = _hcap_event_edge((lh - la) * h_scale, eff, sg)
                if full_projection:
                    ad_attack_diff[i] = float(a_diff * sg)
                    ad_defense_allow_edge[i] = float(-b_sum * sg)
            elif is_home_tt:
                edge14 = (lh * h_scale - eff) * sg
                if full_projection:
                    ad_attack_diff[i] = float(a_diff * sg)
                    ad_defense_allow_edge[i] = float(b_sum * sg)
            else:
                edge14 = (la * h_scale - eff) * sg
                if full_projection:
                    ad_attack_diff[i] = float(-a_diff * sg)
                    ad_defense_allow_edge[i] = float(b_sum * sg)
            ad_event_edge[i] = float(np.clip(edge14, -4.0, 4.0))

        if full_projection:
            # F08 跨市场条件定价残差 + Pinnacle vs Bet365 开盘分歧
            if mc == "corner":
                xm_cond_resid_z[i] = float(xm_cor_resid.get(fid, 0.0) * sg)
                if ish:
                    xm_half_cond_resid_z[i] = float(xm_ch_resid.get(fid, 0.0) * sg)
            elif mc == "card":
                xm_cond_resid_z[i] = float(xm_card_resid.get(fid, 0.0) * sg)
            elif mc == "goal" and ish:
                xm_half_cond_resid_z[i] = float(xm_gh_resid.get(fid, 0.0) * sg)

            po = pin_open.get(fid)
            bo = b365_open.get(fid)
            if po and bo:
                # 按合同匹配最直接的开盘市场（角球匹配 corner_line、让球匹配 asian_handicap、进球匹配 goal_line，其余用 1x2 主胜差）。
                ref_mk = "corner_line" if mc == "corner" else ("asian_handicap" if kd == "hcap" else "goal_line")
                if ref_mk in po and ref_mk in bo:
                    p_ln, p_p1, _ = po[ref_mk]
                    b_ln, b_p1, _ = bo[ref_mk]
                    if p_ln is not None and b_ln is not None and p_p1 is not None and b_p1 is not None:
                        # Pinnacle 更看大/更看主时为正（乘方向符号对齐）
                        ln_d = (b_ln - p_ln) if ref_mk == "asian_handicap" else (p_ln - b_ln)
                        pin_line_diff[i] = float(np.clip(ln_d * sg, -1.5, 1.5))
                        pin_prob_diff[i] = float(np.clip((p_p1 - b_p1) * sg, -0.25, 0.25))
                elif "1x2" in po and "1x2" in bo and kd == "hcap":
                    pin_prob_diff[i] = float(np.clip((po["1x2"][0] - bo["1x2"][0]) * sg, -0.25, 0.25))

        # F15 临盘首发身价完整度 + 意外首发事件贡献
        if include_live_xi:
            f15 = f15_match.get(fid)
            if f15:
                hmv, hg_, hc_, hk_, amv, ag_, ac_, ak_ = f15
                pair_fn = (
                    (lambda h, a: h - a) if kd == "hcap" else
                    (lambda h, a: h) if is_home_tt else
                    (lambda h, a: a) if is_away_tt else
                    (lambda h, a: h + a)
                )
                live_mv_dir[i] = float(pair_fn(hmv, amv) * sg)
                live_g_imp[i] = float(pair_fn(hg_, ag_) * sg)
                live_c_imp[i] = float(pair_fn(hc_, ac_) * sg)
                live_k_imp[i] = float(pair_fn(hk_, ak_) * sg)

    out_dict = {
        "match_id": mid_arr,
        "market_key": mk_arr,
        "side_tag": df["side_tag"].astype(str).to_numpy(),
        "line": pd.to_numeric(df["line"], errors="coerce").to_numpy(np.float64),
        "state_adj_event_edge": state_adj_event_edge,
        "state_adj_corner_shift": state_adj_corner_shift,
        "ad_event_edge": ad_event_edge,
    }
    if full_projection:
        out_dict.update({
            "ad_attack_diff": ad_attack_diff,
            "ad_defense_allow_edge": ad_defense_allow_edge,
            "xm_cond_resid_z": xm_cond_resid_z,
            "xm_half_cond_resid_z": xm_half_cond_resid_z,
            "pin_vs_b365_prob_diff": pin_prob_diff,
            "pin_vs_b365_line_diff": pin_line_diff,
        })
    if include_live_xi:
        out_dict.update({
            "live_xi_value_ratio_dir": live_mv_dir,
            "live_xi_goal_impact": live_g_imp,
            "live_xi_corner_impact": live_c_imp,
            "live_xi_card_impact": live_k_imp,
        })

    # 历史训练值先按 float32 落位；仅在 V4 指定的输出边界无损升型。
    if s_tier_dtype == "float64":
        for key in EVENT_EDGE_COLUMNS:
            out_dict[key] = out_dict[key].astype(np.float64)
    out_df = pd.DataFrame(out_dict)
    if out_path is None:
        return out_df
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False)
    print(f"[v32_new_features] 落盘完成: {out_path} ({len(out_df):,}行, {len(out_df.columns)}列, 耗时 {time.perf_counter()-t0:.1f}s)", flush=True)
    return out_path


def compute_event_edge_features(
    target_rows: pd.DataFrame,
    *,
    db_path: Path = DB_PATH,
    as_of_utc: object | dict[int, object] | None = None,
    frozen_f14_bytes: bytes | None = None,
    s_tier_dtype: str = "float32",
    strict_event_stream: bool = False,
) -> pd.DataFrame:
    """为在线或离线目标行计算三项因果 F09/F14 特征，返回顺序与输入一致。"""
    result = build_s_tier_features(
        target_rows,
        None,
        db_path=db_path,
        include_live_xi=False,
        as_of_utc=as_of_utc,
        event_edge_only=True, frozen_f14_bytes=frozen_f14_bytes, s_tier_dtype=s_tier_dtype,
        strict_event_stream=strict_event_stream,
    )
    return result.loc[:, EVENT_EDGE_COLUMNS]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", choices=("early", "live", "both"), default="both")
    p.add_argument("--db", type=Path, default=DB_PATH)
    args = p.parse_args(argv)
    if args.track in ("early", "both"):
        build_s_tier_features(DEFAULT_EARLY, DEFAULT_EARLY_OUT, db_path=args.db, include_live_xi=False)
    if args.track in ("live", "both"):
        build_s_tier_features(DEFAULT_LIVE, DEFAULT_LIVE_OUT, db_path=args.db, include_live_xi=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
