"""五大联赛销售日日常预测，默认使用 V2 主轨与影子轨。

销售日按北京时间当日 12:00 至次日 12:00 切分。常规预测使用本地快照，
显式启用 --fetch-oddspapi 时仅对入选角球和牌盘核价。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import time as _time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CODE_DIR = str(PROJECT_ROOT / "code")
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from app.cloud_scheduler import sales_date  # noqa: E402
from core.common import BIG5_LEAGUES, DB, FIVEDOLLAR_LEAGUES, open_readonly_db  # noqa: E402
from core.settlement import effective_cards  # noqa: E402
from core.picks_common import (  # noqa: E402
    _match_snapshot,
    build_match_explanation_card,
    build_prematch_lines,
    closing_lines_from_row,
    export_picks_bom_csv,
    format_breakeven_hint,
    format_quote_origin,
    format_shift_072_hint,
    load_prematch_snapshots,
    parse_utc,
    render_daily_report_html,
    sales_window as sales_day_window,
    split_daily_tiers,
)
from core.team_lookup import translate_name  # noqa: E402

from model.configs import get_spec  # noqa: E402
from model.core.feature_sets import get_feature_set  # noqa: E402
from model.core.serving import V2ResidentPredictor  # noqa: E402
from model.core.pools import paired_hk_odds  # noqa: E402
from model.core.strategy_plugins import (  # noqa: E402
    StrategyPlugins,
    apply_corner_ext_vip_decision,
    compute_league_card_drift_states,
    evaluate_card_drift_breaker,
    is_corner_ext_candidate,
)
from model.features.v2_prematch import build_v2_prematch_rows, evaluate_match_preflight_gate  # noqa: E402
from model.features.water_lines import (  # noqa: E402
    _TYPICAL_TOTAL_MEAN,
    de_vig_prob,
    solve_poisson_hcap_eff,
    solve_poisson_total_mean,
)
from model.features.v2_schedule_reader import (  # noqa: E402
    discover_sales_day_matches as _discover_v2_sales_day_matches,
    load_v2_history_state,
)
from model.registry.deployment import (
    get_active_thresholds,
    load_active_deployment,
    resolve_deployed_package,
    select_track_deployment as _select_track_deployment,
)  # noqa: E402

# H0+F2 的 t_model 存在盘口尾数偏差，暂时关闭临场 1.5u 加注；待第二梯队修复回测通过后恢复。
LIVE_VIP_STAKING_ENABLED = False

QUOTE_LOG_COLUMNS = [
    "推荐日期", "开赛时间", "联赛", "对阵", "档位", "玩法", "方向", "365盘口", "365港水", "模型分",
    "皇冠盘口", "皇冠港水", "平博盘口", "平博港水", "核价状态", "保本底线参考", "实盘手填平台",
    "实盘手填盘口", "实盘手填港水", "赛果结算", "fixture_id", "market_key", "side_tag",
]


class DailyDataNotReady(RuntimeError):
    """有目标赛程，但输入尚不足以生成可发布的预测。"""


def _compute_daily_ablation(context_rows: pd.DataFrame, feature_candidates: list[str], predictor):
    """批量构造隔离的单特征消融，并保留每场完整时段 peer 的评分语境。"""
    blocks = []
    for feat_idx, feature in enumerate(feature_candidates):
        block = context_rows.copy()
        block[feature] = 0.0
        block["_abl_feature"] = feat_idx
        block["pair_id"] = block["pair_id"].astype(str) + f"__abl_{feat_idx}"
        block["match_id"] = block["match_id"].astype(str) + f"__abl_{feat_idx}"
        blocks.append(block)
    ablated = pd.concat(blocks, ignore_index=True) if blocks else context_rows.iloc[:0].copy()
    if ablated.empty:
        return np.empty((len(feature_candidates), 0)), ablated
    scores, _ = predictor.predict_batch(ablated)
    return np.asarray(scores, dtype=float).reshape(len(feature_candidates), len(context_rows)), ablated
QUOTE_LOG_MANUAL_COLUMNS = ("实盘手填平台", "实盘手填盘口", "实盘手填港水", "赛果结算")


def _format_quote_line(line, market_key: str) -> str:
    """盘口展示统一去掉多余小数；让分正数显式保留正号。"""
    value = float(line)
    if market_key in ("asian_handicap", "corner_asian", "card_asian") and value > 0:
        return f"+{value:g}"
    return f"{value:g}"


def _quote_values(odds_json: str, market_key: str, side_tag: str, target_line=None):
    """按玩法和选单方向读取主盘，并返回 Bet365 同线副盘水位（若存在）。"""
    try:
        markets = json.loads(odds_json) if isinstance(odds_json, str) else odds_json
    except (TypeError, ValueError):
        return None, None, None
    market = markets.get(market_key) if isinstance(markets, dict) else None
    if not isinstance(market, dict):
        return None, None, None
    for period in ("closing", "opening"):
        quote = market.get(period)
        if not isinstance(quote, dict):
            continue
        line, dec = quote.get("line"), quote.get(side_tag)
        try:
            dec = float(dec)
            if line is not None and dec > 1.0:
                # 让分盘 line 以主队视角存储，客队选单展示时统一翻转为客队视角。
                is_hcap = "handicap" in market_key or "_asian" in market_key
                view_line = -float(line) if is_hcap and side_tag == "away" else float(line)
                if view_line == 0:
                    view_line = 0.0
                same_hk = None
                if target_line is not None and abs(view_line - float(target_line)) > 1e-6:
                    for alt in market.get("alts", []):
                        try:
                            alt_line = -float(alt["line"]) if is_hcap and side_tag == "away" else float(alt["line"])
                            alt_price = float(alt.get(side_tag))
                            if abs(alt_line - float(target_line)) <= 1e-6 and alt_price > 1.0:
                                same_hk = round(alt_price - 1.0, 3)
                                break
                        except (KeyError, TypeError, ValueError):
                            continue
                return view_line, round(dec - 1.0, 3), same_hk
        except (TypeError, ValueError):
            continue
    return None, None, None


def _v2_quote_fields(row: dict, as_of_iso: str | None = None) -> dict:
    """只保留真实报价来源与采集时间；推算盘使用独立台账标签。"""
    derived = (int(row.get("is_star", 0) or 0) == 1 or str(row.get("pool_tag", "")) == "Derived_Star"
               or row.get("price_origin") == "model_derived")
    return {
        "bookmaker": row.get("bookmaker") or None,
        "quote_time_utc": row.get("quote_time") or row.get("odds_collected_at") or None,
        "pool_tag": "derived_star" if derived else "real_main",
    }


def attach_peer_bookmaker_quotes(
    shown_df: pd.DataFrame, db_path: Path, *, as_of_utc: datetime | None = None,
) -> pd.DataFrame:
    """只读查询最终展示行的皇冠和平博报价；缺表或缺价时安全降级。"""
    result = shown_df.copy()
    quote_columns = ["crown_line", "crown_hk", "crown_quote_text", "crown_quote_time_status",
                     "pinnacle_line", "pinnacle_hk", "pinnacle_quote_text", "pinnacle_quote_time_status", "breakeven_hint"]
    if result.empty:
        for column in quote_columns:
            result[column] = pd.Series(dtype=object)
        return result
    for column in quote_columns:
        result[column] = None
    result["crown_quote_time_status"] = ""
    result["pinnacle_quote_time_status"] = ""
    result["crown_quote_text"] = "待联网速查"
    result["pinnacle_quote_text"] = "待联网速查"
    markets = result.get("market_key", pd.Series("", index=result.index))
    result["breakeven_hint"] = markets.map(lambda value: format_breakeven_hint(str(value or "")))
    fixture_ids = result.get("fixture_id", result.get("match_id", pd.Series(dtype=object)))
    ids = list(dict.fromkeys(str(value) for value in fixture_ids if pd.notna(value) and str(value)))
    if not ids:
        return result
    try:
        with open_readonly_db(db_path) as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(fixture_odds_multi)")}
            fetched_at = "fetched_at" if "fetched_at" in columns else "NULL AS fetched_at"
            placeholders = ",".join("?" for _ in ids)
            rows = conn.execute(
                f"SELECT fixture_id, lower(bookmaker), odds_json, {fetched_at} FROM fixture_odds_multi "
                f"WHERE fixture_id IN ({placeholders}) AND lower(bookmaker) IN ('crown', 'pinnacle')", ids,
            ).fetchall()
    except (sqlite3.Error, OSError, ValueError):
        return result
    odds_by_peer = {}
    cutoff = as_of_utc.astimezone(timezone.utc) if as_of_utc is not None else None
    # 同场同庄可能累积多条报价；历史恢复只取采集时点不晚于 as_of 的最新一条。
    for fid, bookmaker, odds, fetched_at in rows:
        quote_dt = parse_utc(fetched_at)
        if cutoff is not None and (quote_dt is None or quote_dt > cutoff):
            continue
        key = (str(fid), bookmaker)
        previous = odds_by_peer.get(key)
        if previous is None or (quote_dt is not None and (previous[2] is None or quote_dt > previous[2])):
            odds_by_peer[key] = (odds, fetched_at, quote_dt)
    n = len(result)
    side_map = {"over": "大", "under": "小", "home": "主", "away": "客"}
    fids = result["fixture_id"].tolist() if "fixture_id" in result else result["match_id"].tolist()
    mkeys = result.get("market_key", pd.Series("", index=result.index)).fillna("").astype(str).tolist()
    stags = result.get("side_tag", pd.Series("", index=result.index)).fillna("").astype(str).tolist()
    opts = result.get("option", pd.Series("", index=result.index)).fillna("").astype(str).tolist()
    dtimes = pd.to_datetime(result.get("decision_time_utc", pd.Series(pd.NaT, index=result.index)), utc=True, errors="coerce").tolist()
    cur_lines = (result["cur_line"] if "cur_line" in result else result.get("line", pd.Series(None, index=result.index))).tolist()
    quote_ts_cache: dict[str, pd.Timestamp] = {}
    for bookmaker, prefix in (("crown", "crown"), ("pinnacle", "pinnacle")):
        statuses = result[f"{prefix}_quote_time_status"].tolist()
        lines = result[f"{prefix}_line"].tolist()
        hks = result[f"{prefix}_hk"].tolist()
        texts = result[f"{prefix}_quote_text"].tolist()
        for i in range(n):
            fixture_id = fids[i]
            if pd.isna(fixture_id):
                continue
            odds_json, fetched_at, _ = odds_by_peer.get((str(fixture_id), bookmaker), (None, None, None))
            if not odds_json:
                continue
            decision_time = dtimes[i]
            if fetched_at not in quote_ts_cache:
                quote_ts_cache[fetched_at] = pd.to_datetime(fetched_at, utc=True, errors="coerce")
            quote_time = quote_ts_cache[fetched_at]
            time_ok = False
            if pd.notna(decision_time) and pd.notna(quote_time):
                age = decision_time - quote_time
                time_ok = age >= pd.Timedelta(0) and age <= pd.Timedelta(hours=36)
            statuses[i] = "已核验" if time_ok else "未核验"
            if pd.notna(decision_time) and pd.notna(quote_time) and not time_ok:
                continue
            mk, st = mkeys[i], stags[i]
            line, hk, same_hk = _quote_values(odds_json, mk, st, cur_lines[i])
            lines[i] = line
            hks[i] = hk
            if line is not None and hk is not None:
                side_label = side_map.get(st, opts[i] or st)
                text = f"{side_label} {_format_quote_line(line, mk)} @ {hk:.2f}"
                if same_hk is not None:
                    text += f"（同线 {_format_quote_line(float(cur_lines[i]), mk)} @ {same_hk:.2f}）"
                texts[i] = text
        result[f"{prefix}_quote_time_status"] = statuses
        result[f"{prefix}_line"] = pd.Series(lines, index=result.index, dtype=object)
        result[f"{prefix}_hk"] = pd.Series(hks, index=result.index, dtype=object)
        result[f"{prefix}_quote_text"] = texts
    return result


def append_quote_check_log(shown_df: pd.DataFrame, *, target_day: str, log_path: Path) -> Path:
    """幂等更新核价台账，并保留已手填的平台、盘口、水位和赛果。"""
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(target, encoding="utf-8-sig", dtype=str).fillna("") if target.exists() else pd.DataFrame(columns=QUOTE_LOG_COLUMNS)
    old = old.reindex(columns=QUOTE_LOG_COLUMNS, fill_value="")
    existing = {
        (row["推荐日期"], row["fixture_id"], row["market_key"], row["side_tag"]): row
        for row in old.to_dict(orient="records")
    }
    for row in shown_df.to_dict(orient="records"):
        fixture_id = row.get("fixture_id", row.get("match_id", ""))
        market_key, side_tag = row.get("market_key", ""), row.get("side_tag", "")
        key = (str(target_day), str(fixture_id or ""), str(market_key or ""), str(side_tag or ""))
        crown_status = str(row.get("crown_quote_time_status") or "")
        pinnacle_status = str(row.get("pinnacle_quote_time_status") or "")
        # 仅显式标记为“已核验”才通过核价，缺失状态不得默认放行。
        crown_time_ok = crown_status == "已核验"
        pinnacle_time_ok = pinnacle_status == "已核验"
        has_unverified = (
            crown_status == "未核验"
            or pinnacle_status == "未核验"
            or (pd.notna(row.get("crown_hk")) and row.get("crown_hk") is not None and not crown_time_ok)
            or (pd.notna(row.get("pinnacle_hk")) and row.get("pinnacle_hk") is not None and not pinnacle_time_ok)
        )
        crown_ready = pd.notna(row.get("crown_hk")) and row.get("crown_hk") is not None and crown_time_ok
        pinnacle_ready = pd.notna(row.get("pinnacle_hk")) and row.get("pinnacle_hk") is not None and pinnacle_time_ok
        fresh = {
            "推荐日期": target_day, "开赛时间": row.get("kickoff_bj", ""), "联赛": row.get("league", ""),
            "对阵": row.get("matchup", ""), "档位": row.get("signal_tier", ""), "玩法": row.get("market", market_key),
            "方向": row.get("option", side_tag), "365盘口": row.get("cur_line", row.get("line", "")),
            "365港水": row.get("hk_odds", row.get("hk", "")), "模型分": row.get("score", ""),
            "皇冠盘口": row.get("crown_line", ""), "皇冠港水": row.get("crown_hk", ""),
            "平博盘口": row.get("pinnacle_line", ""), "平博港水": row.get("pinnacle_hk", ""),
            "核价状态": (
                "已核价" if crown_ready and pinnacle_ready else
                "部分核价(缺平博)" if crown_ready else
                "部分核价(缺皇冠)" if pinnacle_ready else
                "未核验" if has_unverified else "待联网速查"
            ),
            "保本底线参考": row.get("breakeven_hint", ""), "实盘手填平台": "", "实盘手填盘口": "",
            "实盘手填港水": "", "赛果结算": "", "fixture_id": fixture_id,
            "market_key": market_key, "side_tag": side_tag,
        }
        prior = existing.get(key, {})
        for column in QUOTE_LOG_MANUAL_COLUMNS:
            if prior.get(column, "") != "":
                fresh[column] = prior[column]
        existing[key] = {column: fresh.get(column, "") for column in QUOTE_LOG_COLUMNS}
    pd.DataFrame(existing.values(), columns=QUOTE_LOG_COLUMNS).to_csv(target, index=False, encoding="utf-8-sig")
    return target


BEIJING = ZoneInfo("Asia/Shanghai")

discover_sales_day_matches = _discover_v2_sales_day_matches


def _resolved_predictor(package: dict) -> V2ResidentPredictor:
    """直接复用部署解析器已验证的反序列化包，避免再次加载模型权重。"""
    predictor = V2ResidentPredictor()
    predictor._pkg = package
    predictor._pkg_path = package["path"]
    predictor._pkg_sha256 = package["package_sha256"]
    return predictor


def _apply_min_season_round(eligible: pd.DataFrame, min_season_round: int | None) -> pd.DataFrame:
    """只从推荐候选中停掉赛季前置轮次，保留原始全量评分导出。"""
    if min_season_round is None:
        return eligible
    if "team_played_min" not in eligible:
        raise ValueError("日常特征缺少 team_played_min，无法执行赛季前置停推")
    played = pd.to_numeric(eligible["team_played_min"], errors="coerce")
    match_round = played + 1
    excluded = eligible[match_round < int(min_season_round)]
    if not excluded.empty:
        excluded_matches = excluded.drop_duplicates("match_id")
        for row in excluded_matches.to_dict(orient="records"):
            played_value = pd.to_numeric(row.get("team_played_min"), errors="coerce")
            played_label = str(int(played_value)) if pd.notna(played_value) else "未知"
            round_label = str(int(played_value) + 1) if pd.notna(played_value) else "未知"
            print(
                f"[停推] {row.get('league', '')} {row.get('home_team', '')} vs "
                f"{row.get('away_team', '')}：本季已赛 {played_label} 场，"
                f"当前第 {round_label} 轮，低于启推第 {int(min_season_round)} 轮。",
                flush=True,
            )
    return eligible[match_round >= int(min_season_round)]


def add_opposite_water(frame: pd.DataFrame) -> pd.DataFrame:
    """在完整未去重的双边盘口上向量化补充对侧港水位置。"""
    out = frame.copy()
    odds = pd.to_numeric(out.get("hk_odds"), errors="coerce")
    if "pair_id" in out and out["pair_id"].notna().all():
        out["opp_hk_odds"] = paired_hk_odds(out)
        valid_self = np.isfinite(odds) & (odds > 0)
        valid_opp = np.isfinite(pd.to_numeric(out["opp_hk_odds"], errors="coerce")) & (out["opp_hk_odds"] > 0)
        valid_pair = valid_self & valid_opp
        out["water_side_tag"] = np.select(
            [~valid_pair, odds < out["opp_hk_odds"], odds > out["opp_hk_odds"]],
            ["待核验", "低水侧", "高水侧"], default="均水",
        )
    else:
        out["opp_hk_odds"] = np.nan
        out["water_side_tag"] = "待核验"
    return out


def _allows_derived_formal(active: dict) -> bool:
    """18 池与 20 池允许单队派生盘参与同场正式排序，且日报与四表落库共用此口径。"""
    from model.core.pools import POOL_ALIASES
    resolved = POOL_ALIASES.get(str(active.get("pool") or ""), str(active.get("pool") or ""))
    return resolved in ("all_20", "excl_corner_hcap")


def _derived_mask(frame: pd.DataFrame) -> pd.Series:
    """识别模型派生/星标单队盘口行，供正式过滤与观察分流共用。"""
    mask = frame.get("price_origin", pd.Series("", index=frame.index)).eq("model_derived")
    if "is_star" in frame:
        mask |= pd.to_numeric(frame["is_star"], errors="coerce").eq(1)
    return mask


def _select_watch_observed(eligible: pd.DataFrame, watch_markets: set[str], thresholds: dict) -> pd.DataFrame:
    """从候选池抽取观察玩法每场最高分项，并打上观察名单标记。"""
    observed = eligible[eligible.get("market", pd.Series(index=eligible.index, dtype=object)).isin(watch_markets)]
    observed = observed.sort_values("score", ascending=False, kind="mergesort").drop_duplicates("match_id")
    observed = observed[observed["score"] >= float(thresholds.get("reference", thresholds["regular"]))].copy()
    if not observed.empty:
        observed["signal_tier"] = "观察名单"
        observed["decision_type"] = "watchlist_only"
        observed["stake_units"] = 0.0
    return observed


def _is_derived_corner_mask(frame: pd.DataFrame) -> pd.Series:
    """识别模型推算的角球盘口行（早盘 A 档按配置禁进正式早盘，只入研究观察）。"""
    mcat = frame.get("mcat", pd.Series("", index=frame.index)).fillna("").astype(str).str.casefold()
    market_key = frame.get("market_key", pd.Series("", index=frame.index)).fillna("").astype(str).str.casefold()
    market_cn = frame.get("market", pd.Series("", index=frame.index)).fillna("").astype(str)
    is_corner = mcat.eq("corner") | market_key.str.contains("corner", regex=False) | market_cn.str.contains("角", regex=False)
    return _derived_mask(frame) & is_corner


def _formal_daily_candidates(
    eligible: pd.DataFrame,
    observed: pd.DataFrame,
    active: dict,
    watch_markets: set[str],
    *,
    track_name: str = "early",
) -> pd.DataFrame:
    """排除观察玩法，并按部署池与轨道开关决定派生盘口是否进入正式候选。"""
    derived = _derived_mask(eligible)
    allow_derived = _allows_derived_formal(active)
    if allow_derived and derived.any():
        eligible.loc[derived, "price_origin"] = "model_derived"
        eligible.loc[derived, "quote_basis"] = "derived_research"
    formal = eligible[~eligible.index.isin(observed.index)] if not watch_markets else eligible[
        ~eligible.get("market", pd.Series(index=eligible.index, dtype=object)).isin(watch_markets)
    ]
    if not allow_derived:
        return formal.loc[~derived.reindex(formal.index, fill_value=False)]
    if track_name == "early" and bool(active.get("early_drop_derived_corner", False)):
        drop_dc = _is_derived_corner_mask(formal)
        formal = formal.loc[~drop_dc]
    return formal


def _card_market_mask(frame: pd.DataFrame) -> pd.Series:
    """识别牌类候选，兼容 mcat 与市场键两种数据来源。"""
    mcat = frame.get("mcat", pd.Series("", index=frame.index)).astype(str).str.casefold()
    market_key = frame.get("market_key", pd.Series("", index=frame.index)).astype(str).str.casefold()
    return mcat.eq("card") | market_key.str.contains("card", regex=False)


def _mark_referee_card_blocks(frame: pd.DataFrame) -> pd.DataFrame:
    """给全量评分行写入稳定字符串标记，不删除诊断与落盘记录。"""
    out = frame.copy()
    referee_flag = out.get("referee_valid", pd.Series("0", index=out.index)).fillna("0").astype(str)
    out["referee_valid"] = referee_flag.where(referee_flag.isin(("0", "1")), "0")
    out["card_ref_blocked"] = np.where(out["referee_valid"].eq("0") & _card_market_mask(out), "1", "0")
    return out


def _exclude_blocked_card_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    """只从候选层剔除无裁判牌盘，goal/corner 与全量 scores 保持不变。"""
    return frame.loc[~frame.get("card_ref_blocked", pd.Series("0", index=frame.index)).astype(str).eq("1")]


def _corner_candidates(eligible: pd.DataFrame, main: pd.DataFrame) -> pd.DataFrame:
    """主推限流结束后独立挑选三池临场角球，每场一条且不重复主推合同。"""
    markets = {"corner_line", "away_corner_ft", "away_corner_h1"}
    corner = eligible.loc[
        eligible.get("market_key", pd.Series("", index=eligible.index)).astype(str).isin(markets)
        & pd.to_numeric(eligible["score"], errors="coerce").ge(1.50)
    ].copy()
    if corner.empty:
        return corner.assign(signal_track=pd.Series(dtype=str))
    for column in ("market_key", "side_tag", "line", "pair_id"):
        if column not in corner:
            corner[column] = ""
    if not main.empty:
        contract = ["match_id", "market_key", "side_tag", "line"]
        main_keys = set(map(tuple, main.reindex(columns=contract).astype(str).to_numpy()))
        corner = corner.loc[
            ~corner.reindex(columns=contract).astype(str).apply(tuple, axis=1).isin(main_keys)
        ]
    corner = corner.sort_values(
        ["score", "market_key", "side_tag", "line", "pair_id"],
        ascending=[False, True, True, True, True], kind="mergesort",
    ).drop_duplicates("match_id", keep="first")
    corner = corner.copy()
    corner["signal_track"] = "corner_solo"
    corner["signal_tier"] = "首发角球"
    corner["decision_type"] = "official_pick"
    corner["stake_units"] = 1.0
    return corner


# 主推临场 6 小时逆势避雷针：市场键到 5Dollar 快照字段及逐笔接口名称映射。
_STEAM_MARKET_MAP = {
    "asian_handicap": ("asian_handicap", "asian", True),
    "goal_line": ("goal_line", "goalline", False),
    "asian_handicap_half": ("asian_handicap_half", "asian_half", True),
    "goal_line_half": ("goal_line_half", "goalline_half", False),
    "corner_line": ("corner_line", "corner", False),
    "corner_line_half": ("corner_line_half", "corner_half", False),
    "corner_asian": ("corner_asian", "corner_asian", True),
    "card_line": ("card_line", "cards", False),
    "card_asian": ("card_asian", "cards_asian", True),
    "home_card_ft": ("card_line", "cards", False),
    "away_card_ft": ("card_line", "cards", False),
    "home_corner_ft": ("corner_line", "corner", False),
    "away_corner_ft": ("corner_line", "corner", False),
    "home_corner_h1": ("corner_line_half", "corner_half", False),
    "away_corner_h1": ("corner_line_half", "corner_half", False),
    "home_goal_ft": ("goal_line", "goalline", False),
    "away_goal_ft": ("goal_line", "goalline", False),
}


def _safe_float(val) -> float | None:
    try:
        x = float(val)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _parse_quote_line_odds(quote: dict | None, is_hcap: bool) -> tuple[float | None, float | None, float | None]:
    """从单条盘口报价中解析 (盘口线, over/home 欧赔, under/away 欧赔)。"""
    if not isinstance(quote, dict):
        return None, None, None
    ln = _safe_float(quote.get("handicap") if "handicap" in quote else quote.get("line"))
    k1, k2 = ("home", "away") if is_hcap else ("over", "under")
    o1, o2 = _safe_float(quote.get(k1)), _safe_float(quote.get(k2))
    if ln is not None and o1 and o2 and o1 > 1.0 and o2 > 1.0:
        return ln, o1, o2
    return None, None, None


def _parse_quote_line_prob(quote: dict | None, is_hcap: bool) -> tuple[float | None, float | None]:
    """从单条盘口报价中解析 (盘口线, over/home 侧去水隐含概率)，供角球跨庄开盘价差复用。"""
    if not isinstance(quote, dict):
        return None, None
    ln = _safe_float(quote.get("handicap") if "handicap" in quote else quote.get("line"))
    k1, k2 = ("home", "away") if is_hcap else ("over", "under")
    return ln, de_vig_prob(_safe_float(quote.get(k1)), _safe_float(quote.get(k2)))


def _select_6h_steam_pair(
    entries: list[tuple[float, float, float, float]],
    target_ref_ts: float,
    *,
    min_span_sec: float = 3 * 3600.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """按真实 UTC 时间戳排序并选出 (ref_quote, cur_quote)，强制参照报价早于当前至少 min_span_sec。"""
    if len(entries) < 2:
        return None
    ordered = sorted(entries, key=lambda x: x[0])
    cur_ts, cur_ln, cur_o1, cur_o2 = ordered[-1]
    older = [x for x in ordered[:-1] if x[0] <= cur_ts - min_span_sec]
    if not older:
        return None
    _, ref_ln, ref_o1, ref_o2 = min(older, key=lambda x: abs(x[0] - target_ref_ts))
    return (ref_ln, ref_o1, ref_o2), (cur_ln, cur_o1, cur_o2)


def _calc_live_steam_6h(
    row: dict, *, db_path: Path, as_of: datetime, history_fetcher=None,
) -> tuple[float | None, str]:
    """用无参数泊松等效线计算临场前 6 小时同方向标准差变动 z（正=顺势，负=逆势）。

    统一复用 water_lines.py 的无参数泊松反解，消除经验换档系数：
      - 大小盘：z = sgn * (μ_cur - μ_ref) / sqrt(μ_ref)；
      - 让盘：z = -sgn * (eff_cur - eff_ref) / sqrt(typical_total_mean)，其中 eff = -(μ_h - μ_a)。

    取价优先级：
      1) 本地只读 odds_snapshots 中早于 as_of-3h 且最接近 as_of-6h 的 Bet365 快照（0 额外请求）；
      2) 若本地无足够早的快照，按需调用 5Dollar odds_history（仅针对 1~3 场拟发主推）；
      3) 均无数据、反解失败或网络异常返回 (None, reason)，上层优雅放行（fail-open）。
    """
    mkey = str(row.get("market_key") or "").strip().lower()
    mapping = _STEAM_MARKET_MAP.get(mkey)
    if not mapping:
        return None, "unmapped_market"
    snap_mkt, hist_mkt, is_hcap = mapping
    fid_str = str(row.get("fixture_id") or row.get("match_id") or "").strip()
    if not fid_str:
        return None, "missing_fixture_id"
    side = str(row.get("side_tag") or "").strip().lower()
    sgn = 1.0 if side in ("over", "home") else -1.0
    as_of_ts = as_of.timestamp()
    target_ref_ts = as_of_ts - 6 * 3600

    # 1) 优先只读查本地 odds_snapshots（含早盘 19:00 与临场快照），零额外 API 请求。
    ref_quote = cur_quote = None
    src_tag = "no_6h_data"
    if db_path and Path(db_path).is_file():
        try:
            with open_readonly_db(db_path) as conn:
                snaps = conn.execute(
                    """SELECT collected_at, odds_json FROM odds_snapshots
                       WHERE fixture_id = ? AND lower(bookmaker) = 'bet365'
                       ORDER BY collected_at ASC""",
                    (fid_str,),
                ).fetchall()
            parsed = []
            for cat, ojson in snaps:
                try:
                    ts = datetime.fromisoformat(str(cat).replace("Z", "+00:00")).timestamp()
                    if ts > as_of_ts:
                        continue
                    obj = json.loads(ojson) if ojson else {}
                    mkt_blk = obj.get(snap_mkt) or {}
                    q = mkt_blk.get("closing") or mkt_blk.get("opening")
                    ln, o1, o2 = _parse_quote_line_odds(q, is_hcap)
                    if ln is not None:
                        parsed.append((ts, ln, o1, o2))
                except Exception:
                    continue
            selected = _select_6h_steam_pair(parsed, target_ref_ts)
            if selected is not None:
                ref_quote, cur_quote = selected
                src_tag = "local_snapshot"
        except Exception:
            pass

    # 2) 本地无 3h+ 历史快照时，按需查 5Dollar odds_history（每日仅 1~3 场，失败优雅放行）。
    if ref_quote is None or cur_quote is None:
        ticks = None
        if history_fetcher is not None:
            try:
                ticks = history_fetcher(fid_str, hist_mkt)
            except Exception:
                ticks = None
        else:
            api_key = os.getenv("FIVEDOLLAR_API_KEY")
            if api_key:
                try:
                    from core.common import Client, fivedollar_min_interval
                    client = Client(api_key, min_interval=fivedollar_min_interval(), retry_429=True)
                    resp = client.get(f"/fixtures/{fid_str}/odds/history", bookmaker="bet365", market=hist_mkt)
                    ticks = (resp.get("data") or {}).get("ticks") or resp.get("data") or []
                except Exception:
                    ticks = None
        if isinstance(ticks, list) and ticks:
            vts = []
            for tk in ticks:
                if not isinstance(tk, dict) or not tk.get("recorded_at"):
                    continue
                try:
                    ts = datetime.fromisoformat(str(tk["recorded_at"]).replace("Z", "+00:00")).timestamp()
                except Exception:
                    continue
                if ts <= as_of_ts:
                    ln, o1, o2 = _parse_quote_line_odds(tk, is_hcap)
                    if ln is not None:
                        vts.append((ts, ln, o1, o2))
            selected = _select_6h_steam_pair(vts, target_ref_ts)
            if selected is not None:
                ref_quote, cur_quote = selected
                src_tag = "api_history"

    if ref_quote is None or cur_quote is None:
        return None, "no_6h_data"
    ref_ln, ref_o1, ref_o2 = ref_quote
    cur_ln, cur_o1, cur_o2 = cur_quote
    if is_hcap:
        er = solve_poisson_hcap_eff(ref_ln, ref_o1, ref_o2, market=snap_mkt)
        ec = solve_poisson_hcap_eff(cur_ln, cur_o1, cur_o2, market=snap_mkt)
        if er is None or ec is None:
            return None, "poisson_solve_failed"
        scale = math.sqrt(float(_TYPICAL_TOTAL_MEAN.get(snap_mkt, 4.3)))
        steam = float((-sgn * (ec - er)) / scale)
    else:
        er = solve_poisson_total_mean(ref_ln, ref_o1, ref_o2)
        ec = solve_poisson_total_mean(cur_ln, cur_o1, cur_o2)
        if er is None or ec is None or er <= 0.1:
            return None, "poisson_solve_failed"
        steam = float((sgn * (ec - er)) / math.sqrt(er))
    return steam, src_tag


def _apply_live_steam_veto(
    actionable: pd.DataFrame, *, db_path: Path, active: dict,
    track_name: str, as_of: datetime, history_fetcher=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """临场主推 6 小时逆势避雷针：拦截明显被庄家升水反对的临场主推，绝不误拦独立角球。"""
    thr_raw = active.get("live_steam_veto_threshold")
    if track_name != "live" or thr_raw is None or actionable.empty:
        return actionable, actionable.iloc[0:0].copy()
    thr = float(thr_raw)
    keep_mask = np.ones(len(actionable), dtype=bool)
    steam_vals = np.full(len(actionable), np.nan)
    reasons = [""] * len(actionable)
    records = actionable.to_dict(orient="records")
    for idx, row in enumerate(records):
        # 独立角球池由独立规律驱动，严格豁免主推 6h 逆势拦截。
        if str(row.get("signal_track") or "main") == "corner_solo":
            continue
        steam, src = _calc_live_steam_6h(row, db_path=db_path, as_of=as_of, history_fetcher=history_fetcher)
        if steam is None:
            continue
        steam_vals[idx] = steam
        if steam < thr:
            keep_mask[idx] = False
            reasons[idx] = f"steam_6h_reverse_veto({src}:{steam:+.3f}<{thr:+.3f})"
            print(
                f"[避雷拦截] {row.get('league', '')} {row.get('matchup', row.get('match_id', ''))} "
                f"{row.get('market', '')} {row.get('side_tag', '')}：临场6h逆势 {steam:+.3f} < {thr:+.3f}（来源 {src}）。",
                flush=True,
            )
    out = actionable.copy()
    out["steam_6h"] = steam_vals
    out["veto_reason"] = reasons
    return out.loc[keep_mask].copy(), out.loc[~keep_mask].copy()


def _load_league_card_drift(
    db_path: Path,
    *,
    as_of: datetime,
    lookback_days: int = 540,
) -> dict[str, float]:
    """只读查主库近 540 天五大联赛已成熟完赛，严格因果现算各联赛发牌漂移 delta_log_mkt。

    2026-12-13 决策出处：EXP-V40-CARD-COUNT（方案 C：强上漂 >+0.06 硬熔断 + 私有快照自解释留档）；
    下周复盘点：2026-12-20 前后核对私有快照字段落盘与有无误触发/漏触发。
    严格遵守 150 分钟成熟门禁（kickoff_utc + 150min < as_of_utc），绝不读未成熟或未来场次。
    """
    if not db_path or not Path(db_path).is_file():
        return {}
    as_of_utc = as_of.astimezone(timezone.utc) if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    mature_cutoff = as_of_utc - timedelta(minutes=150)
    # 540 天窗口对应每联赛约 480 场，decay=0.96 截断误差 < 1e-9，且将 2C2G 查询压至 ~0.2s。
    since_iso = (as_of_utc - timedelta(days=int(lookback_days))).date().isoformat()
    upper_iso = (as_of_utc + timedelta(days=1)).date().isoformat()
    id_to_league = {int(FIVEDOLLAR_LEAGUES[lg]): lg for lg in BIG5_LEAGUES if lg in FIVEDOLLAR_LEAGUES}
    if not id_to_league:
        return {}
    league_ids = list(id_to_league.keys())
    marks = ",".join("?" for _ in league_ids)
    try:
        with open_readonly_db(db_path) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "fixtures" not in tables:
                return {}
            has_multi = "fixture_odds_multi" in tables
            has_odds = "fixture_odds" in tables
            has_events = "fixture_events" in tables
            card_expr_parts = []
            joins = []
            if has_multi:
                joins.append("LEFT JOIN fixture_odds_multi m ON m.fixture_id = f.fixture_id AND lower(m.bookmaker) = 'bet365'")
                card_expr_parts.append("json_extract(m.odds_json, '$.card_line')")
            if has_odds:
                joins.append("LEFT JOIN fixture_odds fo ON fo.fixture_id = f.fixture_id")
                card_expr_parts.append("json_extract(fo.bet365_json, '$.card_line')")
            if not card_expr_parts:
                return {}
            card_expr = f"COALESCE({', '.join(card_expr_parts)})" if len(card_expr_parts) > 1 else card_expr_parts[0]
            if has_events:
                joins.append("LEFT JOIN fixture_events fe ON fe.fixture_id = f.fixture_id")
                events_expr = "CASE WHEN COALESCE(f.home_reds, 0) > 0 OR COALESCE(f.away_reds, 0) > 0 THEN fe.events_json ELSE NULL END"
            else:
                events_expr = "NULL"
            sql = f"""
                SELECT f.fixture_id, f.league_id, f.kickoff_utc,
                       f.home_yellows, f.away_yellows, f.home_reds, f.away_reds,
                       {card_expr} AS card_line_json,
                       {events_expr} AS events_json
                FROM fixtures f
                {' '.join(joins)}
                WHERE f.league_id IN ({marks})
                  AND f.home_yellows IS NOT NULL AND f.away_yellows IS NOT NULL
                  AND f.status IN ('finished', 'complete', 'completed', 'FT', '完赛')
                  AND f.kickoff_utc >= ? AND f.kickoff_utc <= ?
            """
            raw_rows = conn.execute(sql, [*league_ids, since_iso, upper_iso]).fetchall()
    except sqlite3.Error:
        return {}

    mature_items: list[tuple[datetime, int, str, float, float]] = []
    for fid, lid, ko_raw, hy, ay, hr, ar, cl_raw, ev_raw in raw_rows:
        if not cl_raw or not ko_raw:
            continue
        try:
            ko_dt = parse_utc(ko_raw)
        except Exception:
            continue
        # 严格成熟门禁：必须在决策时刻前至少 150 分钟开球，避免未完赛或跨时区字符串顺序污染。
        if ko_dt >= mature_cutoff:
            continue
        try:
            cl = json.loads(cl_raw) if isinstance(cl_raw, str) else cl_raw
        except (TypeError, ValueError):
            continue
        if not isinstance(cl, dict):
            continue
        quote = cl.get("closing") if isinstance(cl.get("closing"), dict) else cl.get("opening")
        if not isinstance(quote, dict):
            continue
        line_v = _safe_float(quote.get("line"))
        over_v = _safe_float(quote.get("over"))
        under_v = _safe_float(quote.get("under"))
        if line_v is None or over_v is None or under_v is None or over_v <= 1.0 or under_v <= 1.0:
            continue
        eff_mu = solve_poisson_total_mean(line_v, over_v, under_v)
        if eff_mu is None or not math.isfinite(float(eff_mu)):
            continue
        hr_i, ar_i = int(hr or 0), int(ar or 0)
        if hr_i > 0 or ar_i > 0:
            hc = effective_cards(hy, hr_i, ev_raw, "home")
            ac = effective_cards(ay, ar_i, ev_raw, "away")
            if hc is None or ac is None:
                continue
            total_cards = float(hc + ac)
        else:
            total_cards = float(hy) + float(ay)
        league_name = id_to_league.get(int(lid))
        if not league_name:
            continue
        try:
            fid_int = int(fid)
        except (TypeError, ValueError):
            fid_int = 0
        mature_items.append((ko_dt, fid_int, league_name, total_cards, float(eff_mu)))

    if not mature_items:
        return {}
    mature_items.sort(key=lambda item: (item[0], item[1]))
    history_rows = [(lg, y_tot, mu) for _, _, lg, y_tot, mu in mature_items]
    return compute_league_card_drift_states(history_rows, leagues=BIG5_LEAGUES)


def _annotate_card_drift_columns(
    frame: pd.DataFrame,
    *,
    league_deltas: Mapping[str, float],
    threshold: float | None,
) -> pd.DataFrame:
    """为全量打分与私有快照挂载自解释联赛发牌漂移字段（绝不进入魔搭公开白名单）。"""
    out = frame.copy()
    deltas: list[float | None] = []
    statuses: list[str] = []
    reasons: list[str] = []
    for row in out.to_dict(orient="records"):
        lg = str(row.get("league") or "").strip()
        d_raw = league_deltas.get(lg)
        d_val = round(float(d_raw), 4) if (d_raw is not None and math.isfinite(float(d_raw))) else None
        _, status, reason = evaluate_card_drift_breaker(
            mcat=str(row.get("mcat") or ""),
            market_key=str(row.get("market_key") or ""),
            side_tag=str(row.get("side_tag") or ""),
            league_delta=d_raw,
            threshold=threshold,
        )
        deltas.append(d_val)
        statuses.append(status)
        reasons.append(reason)
    out["league_card_drift_delta"] = deltas
    out["card_drift_breaker_status"] = statuses
    out["card_drift_breaker_reason"] = reasons
    return out


def _apply_card_drift_breaker(
    actionable: pd.DataFrame,
    *,
    league_deltas: Mapping[str, float],
    active: Mapping[str, Any],
    track_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """早盘（18:55）与临场（T-20）统一生效：联赛发牌强上漂（delta > threshold）硬熔断跳过小牌。"""
    thr_raw = active.get("card_drift_breaker_threshold")
    if thr_raw is None or actionable.empty:
        return actionable, actionable.iloc[0:0].copy()
    thr = float(thr_raw)
    keep_mask = np.ones(len(actionable), dtype=bool)
    records = actionable.to_dict(orient="records")
    for idx, row in enumerate(records):
        lg = str(row.get("league") or "").strip()
        d_raw = league_deltas.get(lg)
        blocked, _, reason = evaluate_card_drift_breaker(
            mcat=str(row.get("mcat") or ""),
            market_key=str(row.get("market_key") or ""),
            side_tag=str(row.get("side_tag") or ""),
            league_delta=d_raw,
            threshold=thr,
        )
        if blocked:
            keep_mask[idx] = False
            print(
                f"[发牌熔断]({track_name}) {lg} {row.get('matchup', row.get('match_id', ''))} "
                f"{row.get('market', '')} {row.get('side_tag', '')}：{reason}",
                flush=True,
            )
    return actionable.loc[keep_mask].copy(), actionable.loc[~keep_mask].copy()


def _lookup_corner_ext_open_edge(
    frame: pd.DataFrame, *, db_path: Path, enable_corner_solo: bool = False,
) -> np.ndarray:
    """只读查皇冠/平博 vs Bet365 的角球开盘价差（绝对无泄漏 opening），供跨庄角球重点插件使用。"""
    edges = np.full(len(frame), np.nan)
    if frame.empty or not db_path or not Path(db_path).is_file():
        return edges
    fids = []
    row_fids = []
    cand_flags = []
    for row in frame.to_dict(orient="records"):
        raw_fid = row.get("fixture_id") if row.get("fixture_id") not in (None, "") else row.get("match_id")
        try:
            fid_int = int(raw_fid)
        except (TypeError, ValueError):
            fid_int = None
        row_fids.append(fid_int)
        is_cand = fid_int is not None and is_corner_ext_candidate(
            signal_track=str(row.get("signal_track") or "main"),
            mcat=str(row.get("mcat") or ""),
            market_key=str(row.get("market_key") or ""),
            enable_corner_solo=enable_corner_solo,
        )
        cand_flags.append(is_cand)
        if is_cand:
            fids.append(fid_int)
    uniq_fids = sorted(set(fids))
    if not uniq_fids:
        return edges
    multi_by_fid: dict[int, dict[str, dict]] = {}
    try:
        with open_readonly_db(db_path) as conn:
            marks = ",".join("?" for _ in uniq_fids)
            rows = conn.execute(
                f"""SELECT fixture_id, lower(bookmaker), odds_json FROM fixture_odds_multi
                    WHERE lower(bookmaker) IN ('bet365', 'crown', 'pinnacle')
                      AND fixture_id IN ({marks}) AND odds_json IS NOT NULL""",
                uniq_fids,
            ).fetchall()
        for fid_int, bm, ojson in rows:
            try:
                multi_by_fid.setdefault(int(fid_int), {})[str(bm)] = json.loads(ojson)
            except Exception:
                continue
    except Exception:
        return edges

    for idx, (row, fid_int, is_cand) in enumerate(zip(frame.to_dict(orient="records"), row_fids, cand_flags)):
        if not is_cand or fid_int is None:
            continue
        bms = multi_by_fid.get(fid_int)
        if not bms or "bet365" not in bms:
            continue
        qb = (bms["bet365"].get("corner_line") or {}).get("opening")
        lb, pb = _parse_quote_line_prob(qb, is_hcap=False)
        if pb is None:
            continue
        side = str(row.get("side_tag") or "").strip().lower()
        sgn = 1.0 if side in ("over", "home") else -1.0
        vals = []
        for ext_bm in ("pinnacle", "crown"):
            if ext_bm not in bms:
                continue
            qo = (bms[ext_bm].get("corner_line") or {}).get("opening")
            lo, po = _parse_quote_line_prob(qo, is_hcap=False)
            if po is None:
                continue
            ld = (lo - lb) if (lo is not None and lb is not None) else 0.0
            vals.append(sgn * ((po - pb) + 0.30 * ld))
        if vals:
            edges[idx] = float(np.mean(vals))
    return edges


_CONSENSUS_SIDE_MAP = {
    "over": "over", "大": "over",
    "under": "under", "小": "under",
    "home": "home", "主": "home",
    "away": "away", "客": "away",
    "draw": "draw", "平": "draw",
}


def _norm_consensus_side(value: object) -> str:
    """将早盘/临场方向统一为规范标签，避免中英文方向名不一致导致双确认漏匹配。"""
    raw = str(value or "").strip().casefold()
    return _CONSENSUS_SIDE_MAP.get(raw, raw)


def _norm_match_id_str(value: object) -> str:
    """规范化比赛 ID 字符串（兼容 5Dollar- 前缀与 int64 尾 .0，绝不使用 int32）。"""
    text = str(value or "").strip()
    if text.casefold().startswith("5dollar-"):
        text = text[8:]
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _load_early_consensus_keys(
    target_day: date | None,
    *,
    early_min: float = 1.90,
    drop_derived_corner: bool = True,
    csv_out: Path | None = None,
    early_picks_path: Path | None = None,
) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]]]:
    """读取同销售日早盘正式单，提取达到早盘 VIP 确认门槛的合同键集合。"""
    candidates: list[Path] = []
    if early_picks_path is not None:
        candidates.append(Path(early_picks_path))
    elif target_day is not None:
        day_str = target_day.isoformat()
        if csv_out is not None:
            out_dir = Path(csv_out).parent
            # 线上 local_auto_refresh 将 --csv-out 落在 snapshots/refresh_xxx/ 临时子目录，
            # 必须同时探测父目录 snapshots/ 与标准快照目录，避免临场双确认找不到同日早盘。
            candidates.append(out_dir / f"early_{day_str}.csv")
            candidates.append(out_dir.parent / f"early_{day_str}.csv")
        candidates.append(PROJECT_ROOT / "output" / "studio_feed" / "snapshots" / f"early_{day_str}.csv")
        candidates.append(PROJECT_ROOT / "data" / "runtime" / "snapshots" / f"early_{day_str}.csv")
        candidates.append(PROJECT_ROOT / "output" / "每日推荐" / f"v2_picks_{day_str}.csv")
    src = next((p for p in candidates if p.is_file()), None)
    if src is None:
        return set(), set()
    try:
        early_df = pd.read_csv(src, encoding="utf-8-sig", dtype={"match_id": str, "fixture_id": str})
    except (OSError, UnicodeError, ValueError, pd.errors.EmptyDataError):
        return set(), set()
    if early_df.empty:
        return set(), set()
    # 仅采信正式早盘出手单（排除观察名单、零注单及低于早盘 VIP 确认阈值的单）。
    if "decision_type" in early_df.columns:
        early_df = early_df.loc[early_df["decision_type"].fillna("").astype(str).ne("watchlist_only")]
    if "stake_units" in early_df.columns:
        early_df = early_df.loc[pd.to_numeric(early_df["stake_units"], errors="coerce").fillna(0.0).gt(0.0)]
    scores = pd.to_numeric(early_df.get("score"), errors="coerce")
    early_df = early_df.loc[scores.ge(float(early_min))]
    if early_df.empty:
        return set(), set()
    keys_mk: set[tuple[str, str, str]] = set()
    keys_cn: set[tuple[str, str, str]] = set()
    for row in early_df.to_dict(orient="records"):
        if drop_derived_corner:
            origin = str(row.get("price_origin") or row.get("quote_origin") or "").strip().casefold()
            mcat = str(row.get("mcat") or "").strip().casefold()
            mk = str(row.get("market_key") or "").strip().casefold()
            mcn = str(row.get("market") or "").strip()
            is_dc = (
                ("model_derived" in origin or "推算" in origin or str(row.get("is_star") or "") == "1")
                and (mcat == "corner" or "corner" in mk or "角" in mcn)
            )
            if is_dc:
                continue
        mid = _norm_match_id_str(row.get("match_id") or row.get("fixture_id"))
        side = _norm_consensus_side(row.get("side_tag") or row.get("option") or row.get("side"))
        if not mid or not side:
            continue
        mk_val = str(row.get("market_key") or "").strip().casefold()
        cn_val = str(row.get("market") or "").strip()
        if mk_val:
            keys_mk.add((mid, mk_val, side))
        if cn_val:
            keys_cn.add((mid, cn_val, side))
    return keys_mk, keys_cn


def _apply_board_fields(
    frames: tuple[pd.DataFrame, ...],
    *,
    db_path: Path,
    active: dict,
    track_name: str,
    as_of: datetime,
    target_day: date | None = None,
    csv_out: Path | None = None,
    early_picks_path: Path | None = None,
) -> None:
    """给最终候选单补充 VIP 与注码；V3.4 走纯早临双确认 VIP，旧配置保留 H0+F2 兼容。"""
    vip_policy = str(active.get("vip_policy") or "prob_head")
    if vip_policy == "early_live_consensus":
        early_min = float(active.get("vip_consensus_early_min", 1.90))
        vip_stake = float(active.get("vip_stake_units", 1.5))
        drop_dc = bool(active.get("early_drop_derived_corner", True))
        keys_mk, keys_cn = (
            _load_early_consensus_keys(
                target_day,
                early_min=early_min,
                drop_derived_corner=drop_dc,
                csv_out=csv_out,
                early_picks_path=early_picks_path,
            )
            if track_name == "live"
            else (set(), set())
        )
        for frame in frames:
            if frame.empty:
                continue
            if "signal_track" not in frame:
                frame["signal_track"] = "main"
            frame["p_unb"] = np.nan
            frame["ev"] = np.nan
            frame["ext_vip_boost"] = False
            frame["board_score"] = None
            if track_name != "live":
                frame["is_vip"] = False
                continue
            vip_flags: list[bool] = []
            for row in frame.to_dict(orient="records"):
                mid = _norm_match_id_str(row.get("match_id") or row.get("fixture_id"))
                side = _norm_consensus_side(row.get("side_tag") or row.get("option") or row.get("side"))
                mk_val = str(row.get("market_key") or "").strip().casefold()
                cn_val = str(row.get("market") or "").strip()
                hit = bool(
                    mid and side and (
                        (mk_val and (mid, mk_val, side) in keys_mk)
                        or (cn_val and (mid, cn_val, side) in keys_cn)
                    )
                )
                vip_flags.append(hit)
            frame["is_vip"] = vip_flags
            frame["stake_units"] = np.where(frame["is_vip"], vip_stake, 1.0)
        return

    from model.core.settlement_probability_head import (
        SettlementProbabilityHead, compute_board_score, is_vip_signal,
    )

    for frame in frames:
        if frame.empty:
            continue
        if "signal_track" not in frame:
            frame["signal_track"] = "main"
        if track_name != "live":
            frame["p_unb"] = np.nan
            frame["ev"] = np.nan
            frame["is_vip"] = False
            frame["ext_vip_boost"] = False
            frame["board_score"] = None
            continue

        from model.features.v33_micro_features import build_f2_features
        head_path = PROJECT_ROOT / active.get(
            "prob_head_path", "model/artifacts/prob_heads/h0_f2_live.joblib",
        )
        head, head_meta = SettlementProbabilityHead.load(head_path)
        meta_ok, _ = SettlementProbabilityHead.validate_metadata(
            head_meta, expected_canonical_id=active.get("prod"),
        )
        if not meta_ok:
            # 概率头与当前底座不兼容时安全降级为普通 1u，绝不输出伪装概率或误加仓。
            frame["p_unb"] = np.nan
            frame["ev"] = np.nan
            frame["is_vip"] = False
            frame["ext_vip_boost"] = False
            frame["board_score"] = None
            frame["stake_units"] = 1.0
            continue
        decisions = frame.copy()
        decisions["match_id"] = decisions["match_id"].astype(str)
        decisions["track"] = "live"
        decisions["decision_as_of_utc"] = as_of.isoformat()
        # v2_prematch 不产 target_team 列；按 market_key 与队名归整为规范 home/away/空串，防止旁路合同键缺失或错投。
        mk_series = decisions.get("market_key", pd.Series("", index=decisions.index)).fillna("").astype(str).str.lower()
        inferred_target = np.where(
            mk_series.str.startswith("home_"),
            "home",
            np.where(mk_series.str.startswith("away_"), "away", ""),
        )
        if "target_team" not in decisions:
            decisions["target_team"] = inferred_target
        else:
            raw_target = decisions["target_team"].fillna("").astype(str).str.strip()
            home_s = decisions.get("home_team", pd.Series("", index=decisions.index)).fillna("").astype(str).str.strip()
            away_s = decisions.get("away_team", pd.Series("", index=decisions.index)).fillna("").astype(str).str.strip()
            norm_target = np.where(
                raw_target.isin(["home", "away"]),
                raw_target,
                np.where(
                    inferred_target != "",
                    inferred_target,
                    np.where(
                        (raw_target != "") & (raw_target == home_s),
                        "home",
                        np.where((raw_target != "") & (raw_target == away_s), "away", raw_target),
                    ),
                ),
            )
            decisions["target_team"] = norm_target
        decisions["line"] = pd.to_numeric(
            decisions.get("cur_line", decisions.get("line")), errors="coerce",
        )
        decisions["snapshot_id"] = decisions.get("snapshot_id", decisions["match_id"])
        micro = build_f2_features(decisions, db_path=db_path)
        decisions["foul_supply_demand_edge"] = micro["foul_supply_demand_edge"].to_numpy()
        # 优先喂给概率头严格奇对称的 score_raw_odd；仅缺列测试帧回退到 score。
        z_src = decisions["score_raw_odd"] if "score_raw_odd" in decisions.columns else decisions["score"]
        decisions["z"] = pd.to_numeric(z_src, errors="coerce")
        decisions["hk_odds"] = pd.to_numeric(
            decisions.get("hk_odds", decisions.get("hk")), errors="coerce",
        )
        prediction = head.predict(decisions, extra_cols=("foul_supply_demand_edge",))
        frame["foul_supply_demand_edge"] = decisions["foul_supply_demand_edge"].to_numpy()
        frame["p_unb"] = prediction["p_unb"].to_numpy()
        frame["ev"] = prediction["ev"].to_numpy()
        plugins = StrategyPlugins.from_active(active)
        ext_edges = (
            _lookup_corner_ext_open_edge(frame, db_path=db_path, enable_corner_solo=plugins.enable_corner_solo)
            if plugins.corner_ext_vip_threshold is not None
            else np.full(len(frame), np.nan)
        )
        frame["ext_corner_open_edge"] = ext_edges
        vip_flags, board_scores, ext_boosts = [], [], []
        tracks = frame["signal_track"].astype(str).tolist()
        mcats = (frame["mcat"].astype(str).tolist() if "mcat" in frame else [""] * len(frame))
        mkeys = (frame["market_key"].astype(str).tolist() if "market_key" in frame else [""] * len(frame))
        for p, ev, cold, trk, mc, mk, ext_e in zip(
            prediction["p_unb"], prediction["ev"], prediction["cold_start"], tracks, mcats, mkeys, ext_edges,
        ):
            vip = is_vip_signal(p, ev, cold) if plugins.use_prob_head_vip else False
            bscore = compute_board_score(p, ev, cold)
            vip, bscore, boosted = apply_corner_ext_vip_decision(
                is_vip=vip,
                board_score=bscore,
                cold_start=bool(cold),
                ev=float(ev) if np.isfinite(ev) else float("nan"),
                ext_edge=float(ext_e) if np.isfinite(ext_e) else float("nan"),
                threshold=plugins.corner_ext_vip_threshold,
                signal_track=trk,
                mcat=mc,
                market_key=mk,
                enable_corner_solo=plugins.enable_corner_solo,
            )
            if not LIVE_VIP_STAKING_ENABLED:
                # 概率头仍运行并保留原始字段，只关闭 VIP、加注与 90 分以上看板分。
                vip = False
                boosted = False
                bscore = min(89.0, bscore) if bscore is not None else None
            vip_flags.append(vip)
            board_scores.append(bscore)
            ext_boosts.append(boosted)
        frame["is_vip"] = vip_flags
        frame["ext_vip_boost"] = ext_boosts
        frame["board_score"] = board_scores
        frame["stake_units"] = np.where(frame["is_vip"] & LIVE_VIP_STAKING_ENABLED, 1.5, 1.0)


def _parse_kickoff_bjt(match: Mapping[str, Any]) -> datetime | None:
    """解析赛程开球时刻并转为北京时间；缺失或非法返回 None 交给后续门禁处理。"""
    raw_utc = match.get("kickoff_utc")
    if isinstance(raw_utc, datetime):
        dt = raw_utc if raw_utc.tzinfo is not None else raw_utc.replace(tzinfo=timezone.utc)
        return dt.astimezone(BEIJING)
    if isinstance(raw_utc, str) and raw_utc.strip():
        dt = parse_utc(raw_utc.strip())
        if dt is not None:
            return dt.astimezone(BEIJING)
    raw_bj = match.get("kickoff_bj")
    if isinstance(raw_bj, str) and raw_bj.strip():
        text = raw_bj.strip().replace("/", "-")
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=BEIJING)
            except ValueError:
                continue
    return None


def _format_prematch_diagnostics(
    playable: list[dict],
    scored: pd.DataFrame,
    track_name: str,
) -> str:
    """汇总本批赛前推理的主裁判命中率与盘口水位偏斜分布，便于核对早/临场数据质量。"""
    n_matches = len(playable)
    ref_hits = sum(1 for m in playable if str(m.get("referee") or m.get("ref_name") or "").strip())
    ref_pct = (100.0 * ref_hits / n_matches) if n_matches > 0 else 0.0
    skew_summary = "无数据"
    if not scored.empty and "mkt_water_skew" in scored.columns:
        card_df = scored.loc[scored["mcat"].astype(str).eq("card")] if "mcat" in scored.columns else scored
        vals = pd.to_numeric(card_df["mkt_water_skew"], errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size > 0:
            p50 = float(np.median(vals))
            p90 = float(np.quantile(vals, 0.90))
            abs_p95 = float(np.quantile(np.abs(vals), 0.95))
            skew_summary = f"n={vals.size} p50={p50:+.4f} p90={p90:+.4f} |abs|p95={abs_p95:.4f}"
    return f"[v2_daily] 赛前诊断({track_name}): 裁判命中={ref_hits}/{n_matches}({ref_pct:.1f}%) | 牌盘水位偏斜({skew_summary})"


def _evaluate_prematch_health(
    playable: list[dict[str, Any]],
    scored: pd.DataFrame,
    track_name: str,
) -> list[str]:
    """检测线上赛前关键特征退化（裁判掉零、临场首发缺失、牌盘水位异常），返回红灯原因列表。"""
    alerts: list[str] = []
    n_matches = len(playable)
    if n_matches == 0:
        return alerts
    ref_hits = sum(1 for m in playable if str(m.get("referee") or m.get("ref_name") or "").strip())
    ref_rate = ref_hits / n_matches
    if (track_name == "live" and n_matches >= 1 and ref_hits == 0) or (n_matches >= 3 and ref_hits == 0):
        alerts.append(f"赛前主裁命中为 0% ({ref_hits}/{n_matches})")
    elif n_matches >= 4 and ref_rate < 0.50:
        alerts.append(f"赛前主裁命中率过低 ({ref_hits}/{n_matches}, {ref_rate * 100:.1f}%)")

    if track_name == "live" and n_matches >= 2:
        conf_hits = sum(1 for m in playable if str(m.get("lineup_status") or "") == "confirmed")
        if conf_hits / n_matches < 0.50:
            alerts.append(f"临场官方确认首发覆盖不足 ({conf_hits}/{n_matches}, {conf_hits / n_matches * 100:.1f}%)")

    if not scored.empty and "mkt_water_skew" in scored.columns:
        card_df = scored.loc[scored["mcat"].astype(str).eq("card")] if "mcat" in scored.columns else scored
        if "price_origin" in card_df.columns:
            obs = card_df.loc[card_df["price_origin"].astype(str).eq("observed")]
            if not obs.empty:
                card_df = obs
        vals = pd.to_numeric(card_df["mkt_water_skew"], errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size >= 10:
            zero_rate = float(np.mean(np.abs(vals) < 1e-9))
            abs_p95 = float(np.quantile(np.abs(vals), 0.95))
            if zero_rate >= 0.60 or abs_p95 < 0.005:
                alerts.append(f"牌盘水位偏斜疑似僵死 (n={vals.size}, 零值率={zero_rate * 100:.1f}%, |abs|p95={abs_p95:.4f})")
            elif abs_p95 > 0.12:
                alerts.append(f"牌盘水位偏斜异常偏大 (n={vals.size}, |abs|p95={abs_p95:.4f})")
    return alerts


def _notify_prematch_health_alerts(
    playable: list[dict[str, Any]],
    scored: pd.DataFrame,
    track_name: str,
    target_day: date,
    *,
    record: bool = False,
    state_path: Path | None = None,
) -> list[str]:
    """打印健康红灯告警；正式落库运行且未在当日重复发送时，通过云端 SMTP 链路发邮件告警。"""
    alerts = _evaluate_prematch_health(playable, scored, track_name)
    if not alerts:
        return []
    diag_line = _format_prematch_diagnostics(playable, scored, track_name)
    print(f"[v2_daily][健康红灯]({track_name}) {'；'.join(alerts)}", flush=True)
    if not record:
        return alerts
    dedup_file = state_path or (PROJECT_ROOT / "data" / "runtime" / "prematch_health_alerts.json")
    dedup_key = f"{target_day.isoformat()}:{track_name}:{'|'.join(sorted(alerts))}"
    sent_keys: dict[str, str] = {}
    try:
        if dedup_file.is_file():
            sent_keys = json.loads(dedup_file.read_text(encoding="utf-8"))
    except Exception:
        sent_keys = {}
    if dedup_key in sent_keys:
        return alerts
    try:
        from app.cloud_scheduler import load_env, send_alert_email
        load_env()
        match_preview = "、".join(
            f"{m.get('league', '')} {m.get('home', '')} vs {m.get('away', '')}"
            for m in playable[:6]
        )
        body = "\n".join([
            f"销售日：{target_day.isoformat()}（轨道：{track_name}）",
            f"触发红灯（共 {len(alerts)} 项）：",
            *[f"- {item}" for item in alerts],
            "",
            f"批次诊断：{diag_line}",
            f"涉及场次（前 6 场）：{match_preview or '无'}",
            "",
            "建议动作：立即检查 ECS 赛前采集日志（sync_presnap / PitchAPI / ESPN / 5Dollar）及特征分布体检脚本。",
        ])
        ok = send_alert_email(
            subject=f"[足球看板特征红灯] {target_day.isoformat()} {track_name} ({len(alerts)}项异常)",
            body=body,
        )
        if ok:
            # 仅保留近 30 条去重记录，防止状态文件无限增长。
            sent_keys[dedup_key] = datetime.now(BEIJING).isoformat(timespec="seconds")
            trimmed = dict(list(sent_keys.items())[-30:])
            dedup_file.parent.mkdir(parents=True, exist_ok=True)
            dedup_file.write_text(json.dumps(trimmed, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[v2_daily][健康告警邮件跳过] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    return alerts


def _filter_early_kickoff_window(
    matches: list[dict[str, Any]],
    target_day: date,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """五大早盘专用赛程窗口门禁：仅放行 [目标销售日 19:00, 次日 12:00) 开球的比赛。"""
    early_start = datetime(target_day.year, target_day.month, target_day.day, 19, 0, tzinfo=BEIJING)
    early_end = datetime(target_day.year, target_day.month, target_day.day, 12, 0, tzinfo=BEIJING) + timedelta(days=1)
    kept: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for item in matches:
        ko_bjt = _parse_kickoff_bjt(item)
        if ko_bjt is not None and not (early_start <= ko_bjt < early_end):
            row = dict(item)
            row["skip_reasons"] = list(row.get("skip_reasons") or []) + ["早盘窗口外(开球不在19:00-次日12:00)"]
            skipped.append(row)
        else:
            kept.append(item)
    return kept, skipped


def _fill_scores_quote_origin(scores_export: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """补齐全量打分 CSV 的报价来源，沿用展示端格式与发布端识别词。"""
    if "quote_origin" not in scores_export:
        return scores_export
    quote_origin = scores_export["quote_origin"].astype("string")
    missing = quote_origin.isna() | quote_origin.str.strip().eq("")
    if not missing.any():
        return scores_export

    # 仅遍历缺失行的字典记录，避免 iterrows；price_origin 是真实/推算盘的权威分类。
    scores_export["quote_origin"] = scores_export["quote_origin"].astype("object")
    rows = scored.loc[missing].to_dict(orient="records")
    origins = []
    for row in rows:
        price_origin = str(row.get("price_origin") or "").strip()
        if price_origin == "model_derived":
            row["is_star"] = True
        elif price_origin == "observed":
            row["is_star"] = False
            row["pool_tag"] = None
            # 清除仅用于推算盘展示的星号标记，避免覆盖 observed 的真实报价来源。
            row["market"] = str(row.get("market") or "").removesuffix("*")
        origins.append(format_quote_origin(row))
    scores_export.loc[missing, "quote_origin"] = origins
    return scores_export


def _m06_capture_prediction(context, *, scored, formal, selected, feature_cols, active, package_sha,
                            track, day, as_of, rejects=None, gate_skips=()):
    """抓取评分母集及真实资格/选单视图。不从日报补造未入池行或成熟结算。"""
    if not os.getenv("V4_M06_ARCHIVE_ROOT"):
        return None
    from app.publish_to_modelscope import _digest, _m06_emit, _m06_timing, project_pick
    from verification.m06_candidate_archiver import candidate_roster_sha256
    from dataprep.clock import fixture_int64, planned_cutoff

    def clean(v):
        if pd.isna(v) or v == "":
            return "UNKNOWN"
        return v.isoformat() if isinstance(v, datetime) else v
    def ident(v):
        # 拒收浮点、符号串与越界值，不能把已经损失精度的 ID 再转回整数。
        return int(fixture_int64(int(v) if isinstance(v, str) and v.isdecimal() else v))

    ctx = dict(context, slot=track, day=day.isoformat())
    try:
        candidates, by_id = [], {}
        for r in scored.to_dict("records"):
            line = clean(r.get("cur_line"))
            if line == "UNKNOWN":
                line = clean(r.get("line"))
            q = _v2_quote_fields(r)
            p = {"market":clean(r.get("market_key")), "direction":clean(r.get("side_tag")),
                 "pair_id":clean(r.get("pair_id")), "line":line, "water":clean(r.get("hk_odds",r.get("hk"))),
                 "raw_score":clean(r.get("score_raw_odd")), "raw_probability":clean(r.get("raw_probability")),
                 "line_source":clean(r.get("odds_source")), "price_source":clean(r.get("price_origin")),
                 "bookmaker":clean(q["bookmaker"]), "line_at":clean(q["quote_time_utc"]), "price_at":clean(q["quote_time_utc"]),
                 "pool_tag":q["pool_tag"], "is_card":("card" in str(r["market_key"])) if r.get("market_key") else "UNKNOWN",
                 "snapshot_id":clean(r.get("snapshot_id")), "referee_id":clean(r.get("referee_id")),
                 "referee_version":clean(r.get("referee_version")), "referee_role":clean(r.get("referee_role")),
                 "timing":_m06_timing(ctx, kickoff_at=clean(r.get("kickoff_utc")))}
            key = json.dumps([p[k] for k in ("pair_id","market","direction","line","line_source","price_source","bookmaker")],
                             ensure_ascii=False, separators=(",",":"), allow_nan=False)
            member = {"key":key, "fixture_id":ident(r["fixture_id"])}
            by_id[r["_score_row_id"]] = member
            candidates.append({**member, "payload":p})
        if len({(m["fixture_id"],m["key"]) for m in by_id.values()}) != len(candidates):
            raise ValueError("duplicate frozen opportunity identity")
        # 快照只绑定真实读取的数据和已解析的包；绝不从文件时间戳或末级选单生成身份。
        assets = dict(model_sha256=package_sha, feature_sha256=_digest(list(feature_cols)),
                      config_sha256=_digest({k:v for k,v in active.items() if not k.startswith("_")}),
                      strategy_sha256=_digest({k:v for k,v in active.items() if not k.startswith("_") and k != "packages"}))
        if not ctx.get("input_snapshot"):
            source = [{**m, "payload":{k:v for k,v in m["payload"].items() if k != "timing"}} for m in candidates]
            feature_rows = [[clean(v) for v in row] for row in scored[list(feature_cols)].itertuples(index=False,name=None)]
            ctx["input_snapshot"] = _digest([ctx["data_asof"],assets,source,feature_rows])
        src = "predict_daily.run_daily_v2:scored_before_filters"
        src_eligible = "predict_daily.run_daily_v2:formal_candidates"
        ctx["archive_receipts"] = {}
        def emit(name, data):
            out = _m06_emit(ctx,name,data)
            ctx["archive_receipts"][name] = {k:out[k] for k in ("status","storage","reason") if k in out}
        def stage(name, ref, rows, *, complete=True, **extra):
            emit(name, dict(input_snapshot=ctx["input_snapshot"],source_ref=ref,rows=rows,complete=bool(complete and not gate_skips),**extra))

        ctx["kickoff_at"] = next(iter(kos)) if len(kos := {r["payload"]["timing"]["kickoff_at"] for r in candidates}) == 1 else "UNKNOWN"
        stage("candidates",src,candidates)
        mids = set(formal["_score_row_id"])
        decisions = [{**m,"eligible":i in mids, **({} if i in mids else
                      {"reject_reason":(rejects or {}).get(i,"outside_formal_candidates")})} for i,m in by_id.items()]
        stage("eligible", src_eligible, [by_id[i] for i in formal["_score_row_id"]], decisions=decisions)
        # 父选择器不导出截断前的名次；按其已冻结的稳定全序对真实入口逐键投影，不从胜出者反推。
        tie = [k for k in ("match_id","market_key","market","side_tag","line") if k in formal]
        rankable = formal.assign(score=pd.to_numeric(formal["score"],errors="coerce")).dropna(subset=["score"])
        ranking = rankable.sort_values(["score",*tie],ascending=[False,*[True]*len(tie)],kind="mergesort")
        if len(ranking) != len(formal):
            ctx["unranked_non_numeric"] = len(formal)-len(ranking)
        stage("ranking","model.core.selector.split_tiers_by_policy:input_order_projection",[
            {**by_id[r["_score_row_id"]],"rank":n,"score":clean(r["score"]),
             "zpen":clean(r.get("peer_conflict_penalty"))} for n,r in enumerate(ranking.to_dict("records"),1)],complete=len(ranking)==len(formal))
        picks, public = [], []
        for r in selected.to_dict("records"):
            item = project_pick(r,day,track,"big5")
            if item is None:
                raise ValueError("selected opportunity has no public identity")
            pick = item[0]
            public.append([pick[k] for k in ("pick_id","line","hk_odds","stake_units")])
            picks.append({"key":pick["pick_id"],"members":[by_id[r["_score_row_id"]]],
                          "payload":{"score":clean(r.get("score")),"decision_type":clean(r.get("decision_type")),
                                     "stake_units":clean(r.get("stake_units")), "signal_track":pick["signal_track"]}})
        if len({p["key"] for p in picks}) != len(picks):
            raise ValueError("duplicate selected public key")
        stage("selected","predict_daily.run_daily_v2:formal_decisions",picks)
        ctx["expected_picks"] = public
        if gate_skips:
            ctx["unscored_fixtures"] = len(gate_skips)
        scope = {"product":"big5_"+track, "clock":"early_1900" if track=="early" else "live_t20",
                 "sales_day":day.isoformat()}
        if track == "early":
            anchor = planned_cutoff("early_1900",sales_day=day)
        else:
            unique = {r["fixture_id"] for r in candidates}
            if len(unique) != 1 or ctx["kickoff_at"] == "UNKNOWN":
                raise ValueError("strict live A/A needs one fixture and its scheduled kickoff")
            kickoff = datetime.fromisoformat(ctx["kickoff_at"])
            anchor = planned_cutoff("live_t20",kickoff_at=kickoff)
            scope.update(fixture_id=next(iter(unique)),kickoff_at=ctx["kickoff_at"])
        if as_of > anchor or gate_skips:
            raise ValueError("strict A/A unavailable: late data cutoff or incomplete preflight roster")
        emit("header",{"scope":dict(scope,decision_at=anchor.isoformat()),"source_ref":"V3.4/predict_daily",
                       "identities":assets,"candidate_receipt":{"source_ref":src,"input_snapshot":ctx["input_snapshot"],
                       "keys_sha256":candidate_roster_sha256(candidates),"count":len(candidates)},
                       **({} if picks else {"no_action_reason":"no formal selections after policy"})})
    except Exception as exc:
        ctx["archive_error"] = str(exc)
        print(f"[M0.06] ARCHIVE_PENDING/UNKNOWN: {exc}",file=sys.stderr,flush=True)
    return ctx


def run_daily_v2(
    target_day: date,
    *,
    league: str | None = None,
    db_path: Path = DB,
    html_out: Path | None = None,
    csv_out: Path | None = None,
    record: bool = False,
    as_of_utc: datetime | None = None,
    fetch_oddspapi: bool = False,
    track: str | None = None,
    no_report: bool = False,
) -> pd.DataFrame:
    """按 active.json 生产轨及可选影子轨打分并导出赛前日报。"""
    t_run = _time.perf_counter()
    as_of = as_of_utc or datetime.now(timezone.utc)
    capture = bool(os.getenv("V4_M06_ARCHIVE_ROOT"))
    executed_at = datetime.now(timezone.utc).isoformat() if capture else None
    def archive_context():
        pred_id = uuid.uuid5(uuid.NAMESPACE_URL, f"v2_prediction:{as_of.isoformat()}").hex
        return {"run_id":f"big5_{track_name}:{pred_id}", "input_snapshot":None,
                "scheduled_at":os.getenv("CLOUD_SCHEDULED_AT_UTC") or "UNKNOWN",
                "data_asof":as_of.isoformat(), "executed_at":executed_at}
    raw_active = load_active_deployment(PROJECT_ROOT)
    cutover_key={"live":"prod_live","early":"prod"}.get(track)
    if cutover_key and str(raw_active.get(cutover_key,"")).startswith("v4.big5_"+track+".cutover."):
        if (record and track=="live") or league or html_out or not no_report:
            raise ValueError("V4 cutover requires a scheduled staged invocation")
        # V4 packet and immutable publication receipt are separate from the legacy forecast ledger.
        # Do not write V4 probabilities as V3.4 score/tier rows. Early --record is accepted only at this staged boundary.
        from app.v4_cutover_wave import run as run_cutover
        return run_cutover(raw_active[cutover_key], target_day, csv_out, as_of, db_path=db_path)
    active, track_name, shadow_id = _select_track_deployment(raw_active, track)
    feature_version = str(active.get("feature_version", "v2"))
    prod_spec = get_spec(active["prod"])
    shadow_spec = get_spec(shadow_id) if shadow_id else None
    if prod_spec.engine != "v2" or (shadow_spec is not None and shadow_spec.engine != "v2"):
        raise ValueError("active.json 配置的 prod/shadow 必须指向 V2 配方")
    v2_state = load_v2_history_state(PROJECT_ROOT)
    t_state = _time.perf_counter()
    matches = _discover_v2_sales_day_matches(
        target_day, v2_state, league=league, db_path=db_path, as_of_utc=as_of,
    )
    if not matches:
        print(f"{target_day} 未发现本地目标赛程。请先同步赛程与赛前盘口快照。")
        if capture:
            # 空赛程读取不是完整的空候选证明；先记不完整观测，不占正式槽。
            try:
                from app.publish_to_modelscope import _m06_emit
                ctx = dict(archive_context(),slot=track_name,day=target_day.isoformat())
                ctx["input_snapshot"] = "schedule_scan:" + ctx["run_id"]
                ctx["archive_error"] = "no observed fixtures; unknown candidate roster"
                _m06_emit(ctx,"candidates",dict(complete=False,input_snapshot=ctx["input_snapshot"],
                          source_ref="predict_daily:schedule_scan",rows=[]))
                if csv_out and no_report:
                    csv_out.parent.mkdir(parents=True,exist_ok=True)
                    csv_out.with_suffix(".m06.json").write_text(json.dumps(ctx),encoding="utf-8-sig")
            except Exception as exc:
                print(f"[M0.06] ARCHIVE_FAILED: {exc}",file=sys.stderr,flush=True)
        # 调度的临时输出为空时仍写明赛程为空，调用方可与异常缺产物区分。
        if csv_out is not None and not csv_out.exists():
            csv_out.parent.mkdir(parents=True, exist_ok=True)
            csv_out.write_text("match_id,kickoff_utc\n", encoding="utf-8-sig")
        return pd.DataFrame()
    # 早盘 18:55 触发冻结盘口，但业务赛程窗口从 19:00 起算；仅在五大早盘轨追加下界，不影响临场或通用销售日。
    early_window_skipped: list[dict[str, Any]] = []
    if track_name == "early":
        matches, early_window_skipped = _filter_early_kickoff_window(matches, target_day)
    playable, skipped_matches = evaluate_match_preflight_gate(
        matches, as_of_utc=as_of, track=track_name,
    )
    if early_window_skipped:
        skipped_matches = early_window_skipped + list(skipped_matches)
    preflight_skips = tuple(skipped_matches) if capture else ()
    t_discover = _time.perf_counter()
    if not playable:
        detail = "；".join(
            f"{m.get('matchup', m.get('match_id', ''))}({'/'.join(m.get('skip_reasons') or [])})"
            for m in skipped_matches[:5]
        )
        raise DailyDataNotReady(f"目标场次未通过赛前门禁，无法执行 V2 推理：{detail or '无可用场次'}")

    prod_package = resolve_deployed_package("prod_live" if track_name == "live" else "prod", active=raw_active)
    shadow_package = resolve_deployed_package("shadow", active=active) if shadow_id else None
    prod_predictor = _resolved_predictor(prod_package)
    shadow_predictor = _resolved_predictor(shadow_package) if shadow_package else None
    t_model = _time.perf_counter()

    feature_cols, _ = get_feature_set(prod_spec.feature_set)
    shadow_cols = get_feature_set(shadow_spec.feature_set)[0] if shadow_spec else ()
    event_cols = {"state_adj_event_edge", "state_adj_corner_shift", "ad_event_edge"}
    # 早盘包与影子包均不消费事件边时，可跳过这段计算；临场保持完整特征。
    include_event_edges = track_name != "early" or bool(event_cols.intersection((*feature_cols, *shadow_cols)))
    df_features = build_v2_prematch_rows(
        playable, db_path=db_path, as_of_utc=as_of, track=track_name,
        feature_version=feature_version,
        include_event_edges=include_event_edges,
        kappa_profile=(prod_package.get("meta", {}).get("kappa_profile")
                       or (prod_package.get("meta", {}).get("metadata") or {}).get("kappa_profile")
                       or active.get("packages", {}).get("prod", {}).get("kappa_profile")
                       or active.get("kappa_profile", "default")),
    )
    t_feat = _time.perf_counter()
    if df_features.empty:
        raise DailyDataNotReady("V2 赛前增量特征为空，无法执行 V2 推理。")
    missing = [column for column in feature_cols if column not in df_features]
    if missing:
        raise ValueError(f"日常特征缺少主轨模型 {active['prod']} 必需字段，拒绝填零伪造推理：{missing[:12]}")
    score_input = df_features.copy()
    # serving 的推理数据不携带任何赛后监督标签。
    score_input = score_input.drop(columns=[c for c in ("outcome", "y_unb", "y_win", "y_push", "unit") if c in score_input])
    # 日报时间与 serving 训练成熟门禁使用同一个决策时刻。
    score_input["decision_time_utc"] = as_of.isoformat()
    score_input["decision_as_of_utc"] = score_input["decision_time_utc"]
    prod_out, prod_stats = prod_predictor.predict_batch(score_input, return_bundle=True)
    if isinstance(prod_out, dict):
        scores_prod = prod_out["score_policy"]
        scores_raw_odd = prod_out["score_raw_odd"]
    else:
        scores_prod = prod_out
        scores_raw_odd = prod_out
    scores_shadow, shadow_stats = (shadow_predictor.predict_batch(score_input) if shadow_predictor
                                   else (np.full(len(score_input), np.nan), {"elapsed_ms": 0.0}))
    t_pred = _time.perf_counter()
    meta_by_mid = {m["match_id"]: m for m in playable}
    scored = score_input.drop(columns=["decision_as_of_utc"])
    scored["score"] = scores_prod
    scored["score_raw_odd"] = scores_raw_odd
    scored["score_shadow"] = scores_shadow
    # 告警与评分归档共用稳定的字符串标记，且不依赖最终推荐筛选结果。
    if "referee_valid" not in scored:
        scored["referee_valid"] = scored["match_id"].map(
            lambda mid: "1" if str(meta_by_mid[mid].get("referee") or meta_by_mid[mid].get("ref_name") or "").strip() else "0"
        )
    scored = _mark_referee_card_blocks(scored)
    scored["_score_row_id"] = np.arange(len(scored))
    scored["model_prod"] = active["prod"]
    scored["model_shadow"] = shadow_id
    for col in ("kickoff_bj", "odds_source", "snapshot_id", "odds_collected_at", "lineup_source", "lineup_fallback"):
        scored[col] = scored["match_id"].map(lambda mid: meta_by_mid[mid].get(col, ""))
    # 对侧水位必须在未去重的双边盘口上先按 pair_id 计算。
    scored = add_opposite_water(scored)
    print(_format_prematch_diagnostics(playable, scored, track_name), flush=True)
    _notify_prematch_health_alerts(playable, scored, track_name, target_day, record=record)
    # 牌盘漂移熔断已关闭时直接短路，避免每波次在热路径扫描 540 天历史库；保留输出列显式标记 disabled。
    card_drift_thr_raw = active.get("card_drift_breaker_threshold")
    card_drift_thr = float(card_drift_thr_raw) if card_drift_thr_raw is not None else None
    league_card_deltas: dict[str, float] = {}
    if card_drift_thr is not None:
        league_card_deltas = _load_league_card_drift(db_path, as_of=as_of)
        if league_card_deltas:
            drift_summary = " / ".join(f"{lg}={val:+.4f}" for lg, val in league_card_deltas.items())
            print(f"[v2_daily] 联赛发牌漂移({track_name}, 熔断>{card_drift_thr:+.3f}): {drift_summary}", flush=True)
        scored = _annotate_card_drift_columns(
            scored, league_deltas=league_card_deltas, threshold=card_drift_thr,
        )
    else:
        scored["league_card_drift_delta"] = np.nan
        scored["card_drift_breaker_status"] = "disabled"
        scored["card_drift_breaker_reason"] = ""
    thresholds = active["thresholds"]
    eligible = scored
    rejected = {}
    def observe_filter(before, after, reason):
        if capture:
            for rid in set(before["_score_row_id"]) - set(after["_score_row_id"]):
                rejected[rid] = reason
    # 保留全量打分明细供 scores.csv 和早临场对照使用，只在正式推荐候选中
    # 执行赛季前四轮停推，避免影响模型诊断与原有 CSV 导出逻辑。
    eligible = _apply_min_season_round(eligible, active.get("min_season_round"))
    # 无有效赛前主裁时整场牌盘不进入正式/观察候选；全量评分行仍保留拦截标记。
    if capture:
        observe_filter(scored, eligible, "min_season_round")
        before_ref = eligible
    eligible = _exclude_blocked_card_candidates(eligible)
    if capture:
        observe_filter(before_ref, eligible, "referee_card_block")
        before_pool = eligible
    if active.get("pool"):
        from model.core.pools import POOL_ALIASES, filter_pool
        resolved_pool = POOL_ALIASES.get(str(active["pool"]), str(active["pool"]))
        if {"mcat", "kind", "is_star"}.issubset(eligible.columns):
            if feature_version == "v3" and "pool_tag" in eligible and resolved_pool in ("all_20", "excl_corner_hcap", "Real_Asian"):
                eligible = eligible.copy()
                eligible["pool_tag"] = eligible["pool_tag"].astype(str).where(
                    eligible["pool_tag"].astype(str) != "Real_Executable", "Real_Asian"
                )
            eligible = filter_pool(eligible, resolved_pool)
        elif "pool_tag" in eligible:
            pool_tags = eligible["pool_tag"].astype(str)
            if resolved_pool in ("all_20", "excl_corner_hcap"):
                if feature_version == "v3":
                    pool_tags = pool_tags.where(pool_tags != "Real_Executable", "Real_Asian")
                eligible = eligible[pool_tags.isin(("Real_Asian", "Derived_Star"))]
                if resolved_pool == "excl_corner_hcap" and {"mcat", "kind"}.issubset(eligible.columns):
                    eligible = eligible[~((eligible["mcat"] == "corner") & (eligible["kind"] == "hcap"))]
            else:
                eligible = eligible[pool_tags == resolved_pool]
        else:
            eligible = eligible.iloc[0:0]
    if capture:
        observe_filter(before_pool, eligible, "outside_configured_pool")
        before_water = eligible
    min_hk = float(active.get("min_hk", 0.76))
    original_hk = pd.to_numeric(eligible.get("hk_odds", eligible.get("hk")), errors="coerce")
    eligible = eligible[original_hk >= min_hk]
    if capture:
        observe_filter(before_water, eligible, "water_missing_or_below_floor")
    # 观察玩法不参与同场正式单竞争；只保留分数较高的单项供日报观察。
    watch_markets = set(active.get("watchlist_only_markets") or [])
    observed = _select_watch_observed(eligible, watch_markets, thresholds)
    # all_20 允许推算盘参与正式排序，但必须保留来源标记；其他池仍按真盘候选处理。
    derived_mask = _derived_mask(eligible)
    allow_derived_formal = _allows_derived_formal(active)
    derived_observed = eligible.iloc[0:0].copy()
    if not allow_derived_formal:
        derived_observed = eligible.loc[derived_mask & ~eligible.index.isin(observed.index)].copy()
    elif track_name == "early" and bool(active.get("early_drop_derived_corner", False)):
        # V3.4 早盘 A 档：模型推算角球不参与早盘正式单竞争，分流至派生研究观察。
        early_dc = _is_derived_corner_mask(eligible) & ~eligible.index.isin(observed.index)
        derived_observed = eligible.loc[early_dc].copy()
    if not derived_observed.empty:
        derived_observed["price_origin"] = "model_derived"
        derived_observed["quote_basis"] = "derived_research"
        derived_observed["decision_type"] = "watchlist_only"
        derived_observed["signal_tier"] = "派生研究观察"
        derived_observed["stake_units"] = 0.0
    formal_candidates = _formal_daily_candidates(
        eligible, observed, active, watch_markets, track_name=track_name,
    )
    if capture:
        observe_filter(eligible, formal_candidates, "watchlist_or_derived_not_formal")
    # 仅临场轨道启用指定玩法降档空场补漏（如客队角球* >= 1.60），早盘保持统一门槛不变。
    live_market_floors = active.get("live_market_regular_thresholds") if track_name == "live" else None
    actionable, reference, watchlist = split_daily_tiers(
        formal_candidates, thresholds=thresholds, watchlist_top_n=active.get("daily_watchlist_top_n", 2),
        match_cap=int(active.get("max_picks_per_match", 1)),
        market_regular_thresholds=live_market_floors,
    )
    actionable = actionable.copy()
    actionable["signal_track"] = "main"
    # 仅显式开启牌漂移熔断时执行；关闭状态短路跳过热路径。
    if card_drift_thr is not None:
        actionable, card_drift_blocked = _apply_card_drift_breaker(
            actionable, league_deltas=league_card_deltas, active=active, track_name=track_name,
        )
        if not card_drift_blocked.empty:
            for row in card_drift_blocked.to_dict(orient="records"):
                skipped_matches.append({
                    "kickoff_bj": row.get("kickoff_bj", ""),
                    "league": row.get("league", ""),
                    "matchup": row.get("matchup", str(row.get("match_id", ""))),
                    "skip_reasons": [str(row.get("card_drift_breaker_reason") or "card_drift_breaker")],
                })
    if track_name == "live":
        # 仅显式开启 6h 避雷针时执行；关闭状态（None）零热路径查库开销。
        if active.get("live_steam_veto_threshold") is not None:
            actionable, vetoed_main = _apply_live_steam_veto(
                actionable, db_path=db_path, active=active, track_name=track_name, as_of=as_of,
            )
            if not vetoed_main.empty:
                for row in vetoed_main.to_dict(orient="records"):
                    skipped_matches.append({
                        "kickoff_bj": row.get("kickoff_bj", ""),
                        "league": row.get("league", ""),
                        "matchup": row.get("matchup", str(row.get("match_id", ""))),
                        "skip_reasons": [str(row.get("veto_reason") or "steam_6h_reverse_veto")],
                    })
        # 默认关闭独立角球副赛道（C1 路线 B 主推已吸收高分角球）；仅显式配置 enable_corner_solo=True 时启用。
        if bool(active.get("enable_corner_solo", False)):
            corner = _corner_candidates(eligible, actionable)
            if not corner.empty:
                actionable = pd.concat([actionable, corner], ignore_index=True, sort=False)
    _apply_board_fields(
        (actionable,),
        db_path=db_path,
        active=active,
        track_name=track_name,
        as_of=as_of,
        target_day=target_day,
        csv_out=csv_out,
    )
    for frame in (reference, watchlist):
        if not frame.empty:
            frame["signal_track"] = "main"
            frame["board_score"] = None
            frame["is_vip"] = False
            frame["ext_vip_boost"] = False
            frame["stake_units"] = frame.get("stake_units", 1.0)
    if not observed.empty:
        watchlist = pd.concat([watchlist, observed], ignore_index=True)
    if not derived_observed.empty:
        watchlist = pd.concat([watchlist, derived_observed], ignore_index=True)
    # 只对最终展示行计算局部去水分与非水位单特征消融；目标盘口的成对两边一起置中。
    shown = pd.concat([actionable, reference, watchlist], ignore_index=True)
    target_matches = set(shown.get("match_id", pd.Series(dtype=object)).dropna().astype(str))
    selected_rows = scored[scored["match_id"].astype(str).isin(target_matches)]
    ablation_started = _time.perf_counter()
    if not selected_rows.empty:
        centered = selected_rows.copy()
        for column in ("water_edge_eff", "mkt_water_skew"):
            if column in centered:
                centered[column] = 0.0
        non_water, _ = prod_predictor.predict_batch(centered)
        non_water_by_row = pd.Series(non_water, index=selected_rows["_score_row_id"].values)
        for frame in (actionable, reference, watchlist):
            frame["non_water_score"] = frame["_score_row_id"].map(non_water_by_row)
            frame["water_delta"] = frame["score"] - frame["non_water_score"]
            frame["water_share_pct"] = frame["water_delta"] / frame["score"].replace(0, np.nan) * 100
        pick_rows = shown.drop_duplicates("pair_id", keep="first")
        feature_candidates = [c for c in feature_cols if c not in {"water_edge_eff", "mkt_water_skew"} and c in selected_rows]
        if feature_candidates:
            # 每个展示场次保留全场/半场 peer；副本按特征隔离 match_id 与 pair_id。
            n_sel = len(selected_rows)
            ablated_matrix, _ = _compute_daily_ablation(selected_rows, feature_candidates, prod_predictor)
            sel_pos_by_row = {int(rid): pos for pos, rid in enumerate(selected_rows["_score_row_id"].to_numpy())}
            pick_pos = np.asarray([sel_pos_by_row[int(rid)] for rid in pick_rows["_score_row_id"].to_numpy()], dtype=int)
            # contributions 形状为 (n_picks, n_features)：正值表示该非水位特征推高了目标盘口得分。
            contributions = pick_rows["score"].to_numpy(dtype=float)[:, None] - ablated_matrix[:, pick_pos].T
            support_by_pair = {
                pair: [{"feature": name, "contribution": float(contributions[i, j])}
                       for j, name in sorted(enumerate(feature_candidates),
                                             key=lambda item: contributions[i, item[0]], reverse=True)[:2]
                       if contributions[i, j] > 0]
                for i, pair in enumerate(pick_rows["pair_id"].tolist())
            }
            for frame in (actionable, reference, watchlist):
                frame["non_water_top_reasons"] = frame["pair_id"].map(support_by_pair)
    ablation_elapsed = _time.perf_counter() - ablation_started
    print(
        f"[v2_daily] 阶段耗时({track_name}): 总计={_time.perf_counter() - t_run:.2f}s | "
        f"历史态={t_state - t_run:.2f}s | 赛程门禁={t_discover - t_state:.2f}s | "
        f"模型加载={t_model - t_discover:.2f}s | 特征构表={t_feat - t_model:.2f}s | "
        f"主推打分={t_pred - t_feat:.2f}s | 解释消融={ablation_elapsed:.2f}s | "
        f"场次={len(playable)} 行={len(score_input)}",
        flush=True,
    )
    quote_candidates = pd.concat([actionable, reference, watchlist], ignore_index=True)
    # 补齐请求匹配所需元数据，但不扩展日报和 CSV 的展示列。
    meta_by_mid = {str(match["match_id"]): match for match in playable}
    for column in ("fixture_id", "kickoff_utc", "home", "away", "league"):
        mapped = quote_candidates["match_id"].astype(str).map(
            lambda mid: meta_by_mid.get(mid, {}).get(column)
        )
        if column not in quote_candidates:
            quote_candidates[column] = mapped
        else:
            quote_candidates[column] = quote_candidates[column].where(quote_candidates[column].notna(), mapped)
    # 即使首轮推理跨过整点，也不再发起新的早盘核价请求。
    early_closed = track_name == "early" and no_report and datetime.now(BEIJING) >= datetime(
        target_day.year, target_day.month, target_day.day, 19, tzinfo=BEIJING)
    if fetch_oddspapi and not early_closed and not quote_candidates.empty:
        from ingest.oddspapi_quotes import fetch_oddspapi_quotes_for_picks

        summary = fetch_oddspapi_quotes_for_picks(quote_candidates, db_path)
        print(f"OddsPapi 角球/牌盘核价：查询 {summary.get('fetched', 0)} 场，更新 {summary.get('updated', 0)} 条，错误 {len(summary.get('errors', []))} 条")
    peer_quotes = attach_peer_bookmaker_quotes(quote_candidates, db_path, as_of_utc=as_of)
    peer_columns = [
        "crown_line", "crown_hk", "crown_quote_text", "crown_quote_time_status",
        "pinnacle_line", "pinnacle_hk", "pinnacle_quote_text", "pinnacle_quote_time_status",
        "breakeven_hint",
    ]
    peer_by_row = peer_quotes.set_index("_score_row_id")[peer_columns] if "_score_row_id" in peer_quotes else pd.DataFrame()
    for frame in (actionable, reference, watchlist):
        if not peer_by_row.empty:
            for column in peer_columns:
                frame[column] = frame["_score_row_id"].map(peer_by_row[column])
        frame["quote_origin"] = [format_quote_origin(row) for row in frame.to_dict(orient="records")]
        shift_min_hk = float(active.get("shift_min_hk", 0.72))
        records = frame.to_dict(orient="records")
        frame["shift_hint"] = [format_shift_072_hint(row, shift_min_hk) for row in records]
        frame["explanation_card"] = [
            json.dumps(build_match_explanation_card({**row, "shift_hint": hint}), ensure_ascii=False)
            for row, hint in zip(records, frame["shift_hint"].tolist())
        ]
    if capture:
        # CSV 只承载公开展示；私有交接写调度器的本次临时目录，不进入 feed。
        try:
            m06 = _m06_capture_prediction(archive_context(),
                scored=scored, formal=formal_candidates, selected=pd.concat([actionable,reference],ignore_index=True),
                feature_cols=feature_cols, active=active, package_sha=prod_package.get("package_sha256"),
                track=track_name, day=target_day, as_of=as_of, rejects=rejected, gate_skips=preflight_skips)
            if csv_out and no_report:
                csv_out.with_suffix(".m06.json").write_text(json.dumps(m06,ensure_ascii=False),encoding="utf-8-sig")
        except Exception as exc:
            print(f"[M0.06] ARCHIVE_FAILED: {exc}",file=sys.stderr,flush=True)
    for frame in (actionable, reference, watchlist):
        frame.drop(columns=["_score_row_id"], errors="ignore", inplace=True)
    shown = pd.concat([actionable, reference, watchlist], ignore_index=True)
    best_prod = scored.sort_values("score", ascending=False, kind="mergesort").drop_duplicates("match_id")
    shadow_compare = None
    if shadow_id:
        best_shadow = scored.sort_values("score_shadow", ascending=False, kind="mergesort").drop_duplicates("match_id")
        shadow_compare = best_prod[["match_id", "matchup", "score"]].merge(
            best_shadow[["match_id", "score_shadow"]], on="match_id", how="left", validate="one_to_one",
        )
        shadow_compare["score_delta"] = shadow_compare["score"] - shadow_compare["score_shadow"]
        shadow_compare = shadow_compare.rename(columns={"score": "prod_score"})
    report_meta = {
        "销售日": target_day.isoformat(), "主推模型": active["prod"], "影子模型": shadow_id or "无（单轨模式）",
        "早盘轨道": track_name, "重心精选": len(actionable), "稳健参考": len(reference),
        "主推耗时毫秒": round(prod_stats["elapsed_ms"], 2),
        "解释消融耗时毫秒": round((_time.perf_counter() - ablation_started) * 1000, 2),
    }
    if shadow_id:
        report_meta["影子耗时毫秒"] = round(shadow_stats["elapsed_ms"], 2)
    title = f"{target_day.isoformat()} V2 日常推荐"
    out_dir = PROJECT_ROOT / "output" / "每日推荐"
    md_path = out_dir / f"v2_picks_{target_day.isoformat()}.md"
    if not no_report:
        (html_out.parent if html_out else out_dir).mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        md_text = f"# {title}\n\n" + "\n".join(f"- **{key}**：{value}" for key, value in report_meta.items())
        md_show_cols = [
            "kickoff_bj", "league", "matchup", "market", "option",
            "line", "hk_odds", "quote_origin", "crown_quote_text", "pinnacle_quote_text", "breakeven_hint",
            "score", "signal_tier", "odds_source",
        ]
        if shadow_id:
            md_show_cols.insert(md_show_cols.index("signal_tier"), "score_shadow")
        for label, frame in (("⭐ 重心精选（全仓）", actionable), ("📌 稳健参考（半仓/参考）", reference), ("每日焦点观察（不计正式战绩）", watchlist)):
            display_frame = frame[[c for c in md_show_cols if c in frame.columns]] if not frame.empty else frame
            md_text += f"\n\n## {label}\n\n" + (display_frame.to_markdown(index=False) if not display_frame.empty else "暂无场次")
            for row in frame.to_dict(orient="records"):
                card = build_match_explanation_card(row)
                md_text += "\n\n" + f"### {card['match']} · {card['signal_tier']}\n" + "\n".join(
                    f"- {reason}" for reason in card["main_reasons"] + card["risk_notes"]
                )
        md_text += "\n\n## 单场门禁跳过明细\n\n"
        md_text += "\n".join(
            f"- {item['kickoff_bj']} {item['league']} {item['matchup']}：{'；'.join(item['skip_reasons'])}"
            for item in skipped_matches
        ) if skipped_matches else "无"
        md_path.write_text(md_text + "\n", encoding="utf-8")
    resolved_csv = csv_out or out_dir / f"v2_picks_{target_day.isoformat()}.csv"
    export_picks_bom_csv(shown, resolved_csv)
    # 轻量索引保留全量打分行，便于回看未进入展示选单的场次与玩法。
    scores_csv = resolved_csv.with_name(f"{resolved_csv.stem}_scores.csv")
    score_columns = [
        "match_id", "fixture_id", "kickoff_utc", "league", "home_team", "away_team",
        "market", "market_key", "side_tag", "line", "hk_odds", "score", "quote_origin",
        "crown_quote_text", "pinnacle_quote_text", "lineup_fallback", "lineup_source",
        "league_card_drift_delta", "card_drift_breaker_status", "card_drift_breaker_reason",
        "referee_valid", "card_ref_blocked",
    ]
    scores_export = scored.reindex(columns=score_columns).copy()
    current_line = scored["cur_line"] if "cur_line" in scored else pd.Series(index=scored.index, dtype=object)
    fallback_line = scored["line"] if "line" in scored else pd.Series("", index=scored.index)
    current_odds = scored["hk_odds"] if "hk_odds" in scored else pd.Series(index=scored.index, dtype=object)
    fallback_odds = scored["hk"] if "hk" in scored else pd.Series("", index=scored.index)
    scores_export["line"] = current_line.replace("", pd.NA).fillna(fallback_line)
    scores_export["hk_odds"] = current_odds.replace("", pd.NA).fillna(fallback_odds)
    _fill_scores_quote_origin(scores_export, scored)
    scores_export = scores_export.fillna("")
    scores_export.to_csv(scores_csv, index=False, encoding="utf-8-sig")
    if not no_report:
        quote_log_dir = csv_out.parent if csv_out else out_dir
        append_quote_check_log(shown, target_day=target_day.isoformat(), log_path=quote_log_dir / "crown_quote_log.csv")
        resolved_html = html_out or out_dir / f"v2_picks_{target_day.isoformat()}.html"
        resolved_html.parent.mkdir(parents=True, exist_ok=True)
        html_text = render_daily_report_html(title, actionable, watchlist, meta=report_meta, shadow_df=shadow_compare, reference_df=reference)
        import html as _html
        skipped_html = "".join(
            f"<li>{_html.escape(str(item['kickoff_bj']))} {_html.escape(str(item['league']))} "
            f"{_html.escape(str(item['matchup']))}：{_html.escape('；'.join(item['skip_reasons']))}</li>"
            for item in skipped_matches
        ) or "<li>无</li>"
        html_text = html_text.replace("</body>", f"<section><h2>单场门禁跳过明细</h2><ul>{skipped_html}</ul></section></body>")
        resolved_html.write_text(html_text, encoding="utf-8")
        print(f"V2 日报已输出：\n  Markdown: {md_path}\n  BOM CSV: {resolved_csv}\n  离线 HTML: {resolved_html}")
    else:
        print(f"V2 预测 CSV 已输出：\n  BOM CSV: {resolved_csv}\n  全量打分 CSV: {scores_csv}")

    if record:
        # 四表记录模块延迟导入，保持日常只读推理与落库解耦。
        from app.predictions import (
            build_v2_forecast_id,
            build_v2_quote_id,
            export_v2_tables_csv,
            record_v2_daily_bundle,
        )
        from core.picks_common import classify_signal_tier

        as_of_iso = as_of.isoformat()
        run_day = target_day.isoformat()
        # 预测快照 ID 随本次 as_of 变化，训练 run ID 仍独立保存在组合键中。
        prediction_run_id = uuid.uuid5(uuid.NAMESPACE_URL, f"v2_prediction:{as_of_iso}").hex
        thresholds = get_active_thresholds(active, track=track_name)
        live_floor_map = {
            str(k): float(v) for k, v in (active.get("live_market_regular_thresholds") or {}).items()
        } if track_name == "live" else {}
        forecasts, quotes, decisions = [], [], []
        forecast_roles = [("prod", active["prod"], "score")]
        if shadow_id:
            forecast_roles.append(("shadow", shadow_id, "score_shadow"))
        for role_name, model_id, score_col in forecast_roles:
            for row in scored.to_dict(orient="records"):
                mid = str(row.get("match_id") or row.get("fixture_id") or "")
                pid = str(row.get("pair_id") or f"{mid}:{row.get('market', '')}:{row.get('option', '')}")
                sc = float(row[score_col])
                row_mkt = str(row.get("market") or "")
                row_thresholds = (
                    {**thresholds, "regular": live_floor_map[row_mkt]}
                    if row_mkt in live_floor_map else thresholds
                )
                tier = classify_signal_tier(sc, row_thresholds)
                side_tag = str(row.get("side_tag") or row.get("option") or "")
                model_package = prod_package if role_name == "prod" else shadow_package
                training_run_id = model_package["meta"].get("run_id") or role_name
                forecast_run_id = f"{training_run_id}:{prediction_run_id}"
                fid = build_v2_forecast_id(forecast_run_id, role_name, mid, pid, side_tag, track_name)
                market_key = str(row.get("market_key") or row.get("market") or "")
                quote_line = row.get("cur_line", row.get("line"))
                snapshot_id = row.get("snapshot_id")
                quote_fields = _v2_quote_fields(row, as_of_iso)
                bookmaker = quote_fields["bookmaker"]
                qid = build_v2_quote_id(snapshot_id, bookmaker, mid, market_key, quote_line, side_tag, track_name)
                card = build_match_explanation_card({**row, "score": sc, "signal_tier": tier})
                forecasts.append({
                    "forecast_id": fid, "run_date": run_day, "as_of_utc": as_of_iso,
                    "model_id": model_id, "role": role_name, "track": track_name,
                    "match_id": mid, "pair_id": pid, "league": row.get("league"),
                    "kickoff_utc": row.get("kickoff_utc"), "home_team": row.get("home_team"),
                    "away_team": row.get("away_team"), "target_team": row.get("target_team"),
                    "mcat": row.get("mcat"),
                    "kind": row.get("kind"), "is_half": int(row.get("is_half", 0) or 0),
                    "side_tag": side_tag,
                    "line": row.get("cur_line", row.get("line")), "score": sc,
                    "signal_tier": tier, "explanation_json": json.dumps(card, ensure_ascii=False),
                })
                if role_name == "prod":
                    quotes.append({
                        "quote_id": qid, "forecast_id": fid, "snapshot_id": snapshot_id,
                        "match_id": mid, "pair_id": pid, "market_key": market_key, "side_tag": side_tag,
                        "quote_source": row.get("odds_source"), "bookmaker": bookmaker,
                        "quote_time_utc": quote_fields["quote_time_utc"],
                        "hk_odds": row.get("hk_odds", row.get("hk")),
                        "line": row.get("cur_line", row.get("line")),
                        "alt_hk": row.get("alt_hk"), "alt_line": row.get("alt_line"),
                        "pool_tag": quote_fields["pool_tag"],
                    })
        # 记录主推正式出手与焦点观察，以及影子模型的同口径决策供周报监控对比。
        decision_roles = [("prod", active["prod"], (actionable, reference, watchlist), prod_package)]
        if shadow_id:
            # 影子轨沿用生产轨的候选池（含派生盘过滤）、水位门槛与观察池过滤，只独立使用影子分数排序。
            shadow_eligible = eligible.assign(score=eligible["score_shadow"])
            shadow_observed = _select_watch_observed(shadow_eligible, watch_markets, thresholds)
            shadow_formal = _formal_daily_candidates(
                shadow_eligible, shadow_observed, active, watch_markets, track_name=track_name,
            )
            shadow_act, shadow_ref, shadow_watch = split_daily_tiers(
                shadow_formal,
                score_col="score", thresholds=thresholds,
                watchlist_top_n=int(active.get("daily_watchlist_top_n", 2)),
                match_cap=int(active.get("max_picks_per_match", 1)),
                market_regular_thresholds=live_market_floors,
            )
            if not shadow_observed.empty:
                shadow_watch = pd.concat([shadow_watch, shadow_observed], ignore_index=True)
            decision_roles.append(("shadow", shadow_id, (shadow_act, shadow_ref, shadow_watch), shadow_package))
        for role_name, model_id, frames, model_package in decision_roles:
            for frame in frames:
                for row in frame.to_dict(orient="records"):
                    mid = str(row.get("match_id") or row.get("fixture_id") or "")
                    pid = str(row.get("pair_id") or f"{mid}:{row.get('market', '')}:{row.get('option', '')}")
                    side_tag = str(row.get("side_tag") or row.get("option") or "")
                    training_run_id = model_package["meta"].get("run_id") or role_name
                    forecast_run_id = f"{training_run_id}:{prediction_run_id}"
                    fid = build_v2_forecast_id(forecast_run_id, role_name, mid, pid, side_tag, track_name)
                    quote_fields = _v2_quote_fields(row, as_of_iso)
                    qid = build_v2_quote_id(
                        row.get("snapshot_id"), quote_fields["bookmaker"], mid,
                        str(row.get("market_key") or row.get("market") or ""),
                        row.get("cur_line", row.get("line")), side_tag, track_name,
                    )
                    is_derived_row = (row.get("price_origin") == "model_derived" or int(row.get("is_star", 0) or 0) == 1)
                    force_watch = is_derived_row and not allow_derived_formal
                    decisions.append({
                        # 自然幂等主键不含随 as_of 变化的运行 ID，重跑保留同一业务键的首次合同。
                        "decision_id": f"{run_day}:{track_name}:{role_name}:dec:{mid}:{pid}:{side_tag}",
                        "forecast_id": fid, "quote_id": qid, "run_date": run_day,
                        "model_id": model_id, "role": role_name, "track": track_name,
                        "match_id": mid, "pair_id": pid,
                        # SQLite 当前只允许 official_pick/watchlist_only；18/20 池下日报与四表保持同一派生单决策，纯真盘池强制观察。
                        "decision_type": ("watchlist_only" if force_watch
                                           else "official_pick" if row.get("decision_type") == "reference_pick"
                                           else row.get("decision_type", "official_pick")),
                        "signal_tier": row.get("signal_tier"),
                        "stake_units": 0.0 if force_watch else float(row.get("stake_units", 1.0)),
                        "exec_hk": row.get("hk_odds", row.get("hk")),
                        "exec_line": row.get("cur_line", row.get("line")),
                        "reason": {"official_pick": "formal_pick", "reference_pick": "reference_pick",
                                   "watchlist_only": "watchlist_only"}.get(
                            "watchlist_only" if force_watch else row.get("decision_type"), "formal_pick"
                        ),
                    })
        record_v2_daily_bundle(db_path, forecasts=forecasts, quotes=quotes, decisions=decisions,
                               keep_existing=track_name == "early")
        # 显式指定日报路径时，将台账 CSV 放到同一临时/目标目录；默认实盘目录保持原样。
        if not no_report:
            tables_dir = csv_out.parent if csv_out else html_out.parent if html_out else out_dir
            export_v2_tables_csv(db_path, tables_dir / "v2_tables")
    return pd.concat([actionable, reference, watchlist], ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="按销售日（北京时间 12:00 至次日 12:00）构建赛前特征并运行 V2 双轨预测"
    )
    parser.add_argument(
        "--date",
        default=None,
        help="目标销售日 YYYY-MM-DD（默认按北京时间中午切换销售日）",
    )
    parser.add_argument(
        "--league",
        default=None,
        choices=list(BIG5_LEAGUES),
        help="可选：仅筛选单个五大联赛",
    )
    parser.add_argument("--save-csv", default=None, help="可选：导出当日双轨全量打分明细 CSV")
    parser.add_argument("--html-out", default=None, help="V2 离线 HTML 报告输出路径")
    parser.add_argument("--csv-out", default=None, help="V2 双层推荐 BOM CSV 输出路径")
    parser.add_argument("--record", action="store_true", help="将 prod 与 shadow 预测写入四表 SQLite 并导出 CSV")
    parser.add_argument("--track", choices=("early", "live"), default=None,
                        help="选择早盘或临场模型轨道（默认 active.json 的 default_track）")
    parser.add_argument("--fetch-oddspapi", action="store_true", help="对最终入选角球/牌盘执行 OddsPapi 核价")
    parser.add_argument("--no-report", action="store_true", help="跳过 Markdown/HTML 报告与核价日志，仅输出预测 CSV")
    parser.add_argument("--as-of-utc", default=None, help="历史恢复决策时点，ISO 8601 且必须带时区")
    parser.add_argument("--engine", choices=("v2",), default="v2", help="推理引擎（仅支持现役 V2）")
    args = parser.parse_args()

    as_of_utc = None
    if args.as_of_utc:
        try:
            as_of_utc = datetime.fromisoformat(args.as_of_utc.replace("Z", "+00:00"))
        except ValueError as exc:
            parser.error(f"--as-of-utc 不是有效 ISO 8601 时间：{exc}")
        if as_of_utc.tzinfo is None or as_of_utc.utcoffset() is None:
            parser.error("--as-of-utc 必须包含时区偏移，例如 2026-12-07T19:00:00+00:00")
        as_of_utc = as_of_utc.astimezone(timezone.utc)

    target_day = date.fromisoformat(args.date) if args.date else sales_date(datetime.now(BEIJING))
    try:
        run_daily_v2(
            target_day,
            league=args.league,
            html_out=Path(args.html_out) if args.html_out else None,
            csv_out=Path(args.csv_out) if args.csv_out else (Path(args.save_csv) if args.save_csv else None),
            record=args.record,
            fetch_oddspapi=args.fetch_oddspapi,
            track=args.track,
            no_report=args.no_report,
            as_of_utc=as_of_utc,
        )
    except DailyDataNotReady as exc:
        print(f"预测输入未就绪：{exc}", file=sys.stderr)
        return 75
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
