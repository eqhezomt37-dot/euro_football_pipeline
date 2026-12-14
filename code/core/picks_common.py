"""模型日预测共用的只读时间、盘口与快照工具。"""
import json
import html
import os
import sqlite3
import tempfile
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import pandas as pd

from core.common import BIG5_LEAGUES, ROOT
from core.settlement import market_row
from core.team_lookup import translate_name

BEIJING = ZoneInfo("Asia/Shanghai")

PREMATCH_LINE_COLUMNS = (
    "主让球", "全场球大小", "主队球大小*", "客队球大小*", "半场主让球", "半场球大小",
    "半场主队球大小*", "半场客队球大小*", "主让角", "全场角大小", "主队角大小*", "客队角大小*",
    "半场主让角*", "半场角大小", "半场主队角大小*", "半场客队角大小*", "主让牌", "全场牌大小",
    "主队牌大小*", "客队牌大小*",
)

# EXP-P7-04 Dev 三季（V25_Score >= 1.7，L2_CONTRACT）的分玩法保本水位参考。
MARKET_BREAKEVEN_WATER = {
    "card_line": (0.58, 0.49, 0.41),
    "card_asian": (0.66, 0.48, 0.35),
    "corner_line": (0.50, 0.42, 0.35),
    "corner_asian": (0.74, 0.69, 0.64),
    "default": (0.65, 0.52, 0.42),
}


def format_breakeven_hint(market_key: str) -> str:
    """格式化 EXP-P7-04 分玩法保本水位标尺；未覆盖玩法使用总体参考。"""
    water = MARKET_BREAKEVEN_WATER.get(str(market_key), MARKET_BREAKEVEN_WATER["default"])
    return f"保本底线(EXP-P7-04参考)：原盘≥{water[0]:.2f}｜退0.25档≥{water[1]:.2f}｜退半档≥{water[2]:.2f}"


def format_quote_origin(row: Mapping[str, Any]) -> str:
    """按报价公司与盘口类型生成日报和解释卡共用的来源文案。"""
    bookmaker = next((value for value in (row.get("quote_bookmaker"), row.get("bookmaker"))
                     if value is not None and not pd.isna(value) and str(value).strip()), "Bet365")
    bookmaker = str(bookmaker).strip()
    normalized = bookmaker.casefold().replace(" ", "")
    if normalized in {"bet365", "365"}:
        bookmaker = "Bet365"
    elif normalized in {"crown", "皇冠"}:
        bookmaker = "Crown"

    is_star = str(row.get("is_star", "")).strip().casefold() in {"1", "true", "yes"}
    market = str(row.get("market", ""))
    is_derived = row.get("pool_tag") == "Derived_Star" or is_star or market.endswith("*")
    return f"{bookmaker or '待核实'}（{'推算盘' if is_derived else '真实盘'}）"


def parse_utc(value, *, tz=timezone.utc, strict: bool = False):
    """把 ISO8601 时间文本统一解析为带时区 datetime（无时区默认按 UTC，默认转为 UTC）。"""
    if not value:
        return None
    try:
        moment = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    except ValueError:
        if strict:
            raise
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(tz) if tz is not None else moment


def sales_window(target_day):
    """返回北京时间销售日窗口：当日 12:00（含）至次日 12:00（不含）。"""
    start = datetime.combine(target_day, time(12, 0), tzinfo=BEIJING)
    return start, start + timedelta(days=1)


def parse_as_of(value):
    """解析预测时点；缺少时区时按北京时间解释。"""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=BEIJING)
    dt = datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=BEIJING)


def to_dec(value):
    """将盘口值转为 Decimal，空值保持 None。"""
    if value is None or value == "":
        return None
    return Decimal(str(value))


def build_prematch_lines(odds_json):
    """从快照推导全套盘口，包括单队推测线。"""
    raw = market_row({}, odds_json or {})
    return {col: to_dec(raw.get(col)) for col in PREMATCH_LINE_COLUMNS}


def load_prematch_snapshots(conn, as_of_utc: str | None = None, *, as_of=None):
    """只加载采集时间不晚于指定时点且严格早于开球的赛前快照。"""
    # as_of 保留旧调用兼容；新调用统一使用含义更明确的 as_of_utc。
    cutoff = as_of_utc if as_of_utc is not None else as_of
    as_of_dt = parse_as_of(cutoff) if cutoff is not None else None
    snaps = {}
    try:
        rows = conn.execute(
            "SELECT id, source, league, fixture_id, kickoff_utc, home_team, away_team, collected_at, odds_json "
            "FROM odds_snapshots ORDER BY collected_at DESC"
        ).fetchall()
    except sqlite3.OperationalError:
        return snaps
    for sid, source, league, fid, ko, home, away, cap, oj in rows:
        if source != "5Dollar" or league not in BIG5_LEAGUES:
            continue
        ko_dt, cap_dt = parse_utc(ko), parse_utc(cap)
        if not ko_dt or not cap_dt or cap_dt >= ko_dt or (as_of_dt is not None and cap_dt > as_of_dt):
            continue
        try:
            odds_dict = json.loads(oj) if oj else {}
        except ValueError:
            continue
        if not isinstance(odds_dict, dict) or not odds_dict:
            continue
        key = (str(fid), ko_dt)
        # 按解析后的真实 UTC 时间比较，防止混入 +08:00 与 Z 时区时文本排序错选旧快照。
        prev = snaps.get(key)
        if prev is None or cap_dt > prev["collected_dt"]:
            snaps[key] = {
                "id": sid, "league": league, "fixture_id": str(fid), "kickoff_utc": ko,
                "kickoff_dt": ko_dt, "home": translate_name(home), "away": translate_name(away),
                "collected_at": cap, "collected_dt": cap_dt, "odds": odds_dict,
            }
    return snaps


def _match_snapshot(snaps, fixture_id, kickoff_dt):
    """按比赛 ID 与开球时间精确匹配；兼容旧测试使用的单 key 字典。"""
    if not fixture_id or not snaps:
        return None
    snap = snaps.get((str(fixture_id), kickoff_dt)) if kickoff_dt else None
    if snap is None:
        cand = snaps.get(str(fixture_id))
        if cand and (cand.get("kickoff_dt") is None or kickoff_dt is None or cand.get("kickoff_dt") == kickoff_dt):
            snap = cand
    if snap and kickoff_dt and snap.get("collected_dt") and snap["collected_dt"] >= kickoff_dt:
        return None
    return snap


def closing_lines_from_row(row):
    """从历史盘口表提取收盘线，空行返回 None。"""
    if not row:
        return None
    return {col: to_dec(row.get(col)) for col in PREMATCH_LINE_COLUMNS}


def classify_signal_tier(score: float, thresholds: Mapping[str, float]) -> str:
    """按部署阈值映射信号档位。"""
    value = float(score)
    if value >= float(thresholds["super_signal"]):
        return "超级强信号"
    if value >= float(thresholds["high_confidence"]):
        return "高强度信号"
    if value >= float(thresholds["regular"]):
        return "常规精选"
    if "reference" in thresholds and value >= float(thresholds["reference"]):
        return "稳健参考"
    return "焦点观察"


def _default_active_thresholds() -> dict[str, float]:
    """统一经 deployment 模块读取现役 active.json 阈值。"""
    from model.registry.deployment import get_active_thresholds

    return get_active_thresholds(project_root=ROOT)


def split_daily_tiers(
    df: pd.DataFrame, *, score_col: str = "score", thresholds: Mapping[str, float] | None = None,
    watchlist_top_n: int = 2, match_cap: int = 1,
    market_regular_thresholds: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按场限单后拆分精选、参考与观察三档；支持临场指定玩法降档空场补漏。"""
    # 未显式传入阈值时跟随现役 active.json，避免静默回退到已退役历史门槛。
    limits = thresholds or _default_active_thresholds()
    if score_col not in df:
        raise ValueError(f"候选表缺少评分列：{score_col}")
    match_col = "match_id" if "match_id" in df else "fixture_id" if "fixture_id" in df else None
    if match_col is None:
        raise ValueError("候选表缺少 match_id 或 fixture_id，无法按场去重")
    ranked = df.copy()
    ranked[score_col] = pd.to_numeric(ranked[score_col], errors="coerce")
    # 同场同分时按稳定次级键排序，避免结果依赖输入行序。
    tie_cols = [c for c in (match_col, "market_key", "market", "side_tag", "line") if c in ranked.columns]
    sort_cols = [score_col, *tie_cols]
    sort_asc = [False, *([True] * len(tie_cols))]
    ranked = ranked.dropna(subset=[score_col]).sort_values(sort_cols, ascending=sort_asc, kind="mergesort")
    # 先识别被执行门禁降级的候选，避免观察单先占掉每场唯一名额导致同场可执行正式单漏单。
    demoted = pd.Series(False, index=ranked.index)
    if "execution_eligible" in ranked:
        demoted |= ranked["execution_eligible"].eq(False)
    if "decision_type" in ranked:
        demoted |= ranked["decision_type"].astype(str).eq("watchlist_only")
    if "exec_action" in ranked:
        demoted |= ranked["exec_action"].astype(str).isin(("watchlist_only", "blocked", "rejected"))
    cap = max(1, int(match_cap))
    reg_default = float(limits["regular"])
    ref_limit = float(limits.get("reference", reg_default))
    overrides = {str(k): float(v) for k, v in (market_regular_thresholds or {}).items()}
    if overrides and "market" in ranked.columns:
        # 先按玩法各自有效门槛筛出达标正式候选，再同场按原分取 Top-1：既不抢占原有 >=regular 正式单，也不被未达标废单遮挡。
        eff_regular = ranked["market"].astype(str).map(overrides).fillna(reg_default)
        eligible_pool = ranked.loc[~demoted]
        passed_pool = eligible_pool.loc[eligible_pool[score_col] >= eff_regular.loc[eligible_pool.index]]
        core = passed_pool.groupby(match_col, sort=False, group_keys=False).head(cap).copy()
        core_matches = set(core[match_col].tolist())
        rem_pool = eligible_pool.loc[~eligible_pool[match_col].isin(core_matches)]
        rem_ranked = rem_pool.groupby(match_col, sort=False, group_keys=False).head(cap)
        refs = rem_ranked[rem_ranked[score_col] >= ref_limit].copy()
        score_watch = rem_ranked[rem_ranked[score_col] < ref_limit].head(max(0, int(watchlist_top_n))).copy()
    else:
        eff_regular = pd.Series(reg_default, index=ranked.index, dtype=float)
        eligible_ranked = ranked.loc[~demoted].groupby(match_col, sort=False, group_keys=False).head(cap)
        core = eligible_ranked[eligible_ranked[score_col] >= reg_default].copy()
        refs = eligible_ranked[(eligible_ranked[score_col] >= ref_limit) &
                               (eligible_ranked[score_col] < reg_default)].copy()
        score_watch = eligible_ranked[eligible_ranked[score_col] < ref_limit].head(max(0, int(watchlist_top_n))).copy()
    demoted_watch = ranked.loc[demoted].groupby(match_col, sort=False, group_keys=False).head(cap).copy()
    watch = pd.concat([demoted_watch, score_watch], ignore_index=True) if not demoted_watch.empty else score_watch
    # 降档放行进正式池的候选按其有效 regular 门槛映射档位，避免正式单误标为“稳健参考”。
    if overrides and not core.empty:
        core_eff = eff_regular.loc[core.index]
        core["signal_tier"] = [
            classify_signal_tier(score, {**limits, "regular": float(reg)})
            for score, reg in zip(core[score_col].tolist(), core_eff.tolist())
        ]
    else:
        core["signal_tier"] = core[score_col].map(lambda score: classify_signal_tier(score, limits))
    for frame in (refs, watch):
        frame["signal_tier"] = frame[score_col].map(lambda score: classify_signal_tier(score, limits))
    core["decision_type"] = "official_pick"
    core["stake_units"] = 1.0
    refs["decision_type"] = "reference_pick"
    refs["stake_units"] = 0.5
    watch["signal_tier"] = "焦点观察"
    watch["decision_type"] = "watchlist_only"
    watch["stake_units"] = 0.0
    return tuple(frame.reset_index(drop=True) for frame in (core, refs, watch))


def format_shift_072_hint(row: Mapping[str, Any], min_hk: float = 0.72) -> str:
    """复用水位模块的安全退档估算，仅提示达到最低港水门槛的候选。"""
    from model.features.water_lines import estimate_shifted_hk

    line = row.get("cur_line", row.get("line"))
    try:
        shifted_line = float(line)
        side = row.get("side_tag", row.get("option"))
        if str(row.get("kind", "total")) in ("hcap", "handicap"):
            # 单选盘口始终向更宽松的一档退，让球主客方向共用 +0.25。
            shifted_line += 0.25
        elif side in ("under", "小"):
            shifted_line += 0.25
        else:
            shifted_line -= 0.25
        market = row.get("market_key")
        if not market:
            raw_category = str(row.get("mcat", "goal"))
            category = "goal" if raw_category.startswith("asian_handicap") else raw_category.split("_", 1)[0]
            kind = str(row.get("kind", "total"))
            market = f"{category}_{'line' if kind == 'total' else 'asian'}{'_half' if int(row.get('is_half', 0) or 0) else ''}"
            if category == "goal" and kind != "total":
                market = f"asian_handicap{'_half' if int(row.get('is_half', 0) or 0) else ''}"
        hk = estimate_shifted_hk(float(row.get("hk_odds", row.get("hk"))), str(market))
    except (TypeError, ValueError):
        return ""
    if hk is None or hk < float(min_hk):
        return ""
    return f"安全退 0.25 档参考：盘口 {shifted_line:g}，估算港水 {hk:.3f}；理论参考，请核对实盘真实报价。"


def build_match_explanation_card(row: Mapping[str, Any]) -> dict[str, Any]:
    """仅用赛前候选、模型分数与盘口字段生成解释，不读取赛后标签。"""
    score = float(row.get("score", row.get("score_prod", 0.0)) or 0.0)
    market = str(row.get("market") or "盘口")
    option = str(row.get("option") or row.get("side_tag") or "方向待核实")
    line = row.get("cur_line", row.get("line"))
    odds = row.get("hk_odds", row.get("hk", row.get("odds")))
    model_score = row.get("score_shadow")
    reasons = [f"主推模型评分 {score:+.3f}，对应{row.get('signal_tier', classify_signal_tier(score, _default_active_thresholds()))}"]
    if model_score is not None and pd.notna(model_score):
        reasons.append(f"影子模型评分 {float(model_score):+.3f}")
    if row.get("tempo_risk_hint") is not None and pd.notna(row.get("tempo_risk_hint")):
        reasons.append(f"节奏风险提示 {float(row['tempo_risk_hint']):+.2f}")
    if row.get("water_side_tag"):
        reasons.append(f"水位位置：{row['water_side_tag']}（同盘口对侧港水 {row.get('opp_hk_odds', '待核实')}）")
    if row.get("water_delta") is not None and pd.notna(row.get("water_delta")):
        reasons.append(f"水位特征组贡献 {float(row['water_delta']):+.3f}（占 {float(row.get('water_share_pct', 0)):.0f}%），去水后纯基本面参考分 {float(row.get('non_water_score', 0)):+.3f}")
    if row.get("non_water_top_reasons"):
        from model.core.feature_catalog import FEATURE_CN_LABELS
        top = row["non_water_top_reasons"]
        if isinstance(top, str):
            try:
                top = json.loads(top)
            except ValueError:
                top = []
        reasons.extend(f"非水位支撑：{FEATURE_CN_LABELS.get(item['feature'], item['feature'])} {float(item['contribution']):+.3f}" for item in top[:2])
    if row.get("shift_hint"):
        reasons.append(str(row["shift_hint"]))
    quote_origin = format_quote_origin(row)
    quote_detail = quote_origin.replace("（推算盘）", "（推算盘，由真实大小盘+让盘联立推算）")
    reasons.append(f"主推盘口来源：{quote_detail}")
    crown_quote = row.get("crown_quote_text")
    pinnacle_quote = row.get("pinnacle_quote_text")
    if any(isinstance(value, str) and value.strip() for value in (crown_quote, pinnacle_quote)):
        crown_text = str(crown_quote) if crown_quote else "待联网速查"
        pinnacle_text = str(pinnacle_quote) if pinnacle_quote else "待联网速查"
        reasons.append(f"皇冠/平博核价：皇冠 {crown_text}｜平博 {pinnacle_text}")
    breakeven_hint = row.get("breakeven_hint") or format_breakeven_hint(str(row.get("market_key") or ""))
    if breakeven_hint:
        reasons.append(str(breakeven_hint))
    risk = []
    if str(row.get("odds_source", "")).startswith(("缺", "待核实")):
        risk.append("当前盘口来源待核实")
    has_shadow_score = model_score is not None and pd.notna(model_score)
    if has_shadow_score and abs(score - float(model_score)) >= 0.5:
        risk.append("主推与影子评分差异较大")
    if not risk:
        risk.append("模型分数不代表赛果保证，请结合临场盘口变化复核")
    return {
        "match": str(row.get("matchup") or row.get("match") or "本场"),
        "main_reasons": reasons,
        "risk_notes": risk,
        "signal_tier": str(row.get("signal_tier") or classify_signal_tier(score, _default_active_thresholds())),
        "quote_origin": quote_origin,
        "market_summary": f"{market} {option}；盘口线 {line if line is not None else '待核实'}；港水 {odds if odds is not None else '待核实'}；来源 {row.get('odds_source') or '未提供'}",
    }


def render_daily_report_html(
    title: str,
    actionable_df: pd.DataFrame,
    watchlist_df: pd.DataFrame,
    *,
    meta: Mapping[str, Any] | None = None,
    shadow_df: pd.DataFrame | None = None,
    reference_df: pd.DataFrame | None = None,
) -> str:
    """渲染无外链离线日报，赛后标签不进入卡片或汇总。"""
    safe_title = html.escape(str(title))

    def section(label: str, frame: pd.DataFrame, official: bool) -> str:
        if frame.empty:
            return f"<section><h2>{label}</h2><p class='empty'>{'今日空仓，暂无达到正式出手线的场次。' if official else '暂无焦点观察场次。'}</p></section>"
        cards = []
        for row in frame.to_dict(orient="records"):
            card = build_match_explanation_card(row)
            reasons = "".join(f"<li>{html.escape(str(item))}</li>" for item in card["main_reasons"])
            risks = "".join(f"<li>{html.escape(str(item))}</li>" for item in card["risk_notes"])
            cards.append(
                "<article><h3>" + html.escape(card["match"]) + " · " + html.escape(card["signal_tier"]) + "</h3>"
                + f"<p>{html.escape(card['market_summary'])}</p><strong>模型理由</strong><ul>{reasons}</ul>"
                + f"<strong>风险提示</strong><ul>{risks}</ul>"
                + ("<p class='note'>不计入正式战绩</p>" if not official else "") + "</article>"
            )
        return f"<section><h2>{label}</h2>{''.join(cards)}</section>"

    shadow_note = ""
    if shadow_df is not None and not shadow_df.empty:
        shadow_note = f"<section><h2>影子模型对照</h2><p>影子模型覆盖 {len(shadow_df)} 场；评分差异摘要见下表。</p>{shadow_df.to_html(index=False, escape=True, border=0, classes='data')}</section>"
    meta_rows = "".join(f"<li>{html.escape(str(k))}：{html.escape(str(v))}</li>" for k, v in (meta or {}).items())
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
        f"<title>{safe_title}</title><style>body{{font:16px system-ui,'Microsoft YaHei',sans-serif;max-width:1080px;margin:32px auto;padding:0 18px;color:#203040;background:#f3f6f8}}"
        "h1{color:#125b50}section,article{background:white;border-radius:12px;padding:18px;margin:16px 0;box-shadow:0 4px 18px #1231}"
        "article{border-left:5px solid #247a69}h3{margin-top:0}.note{color:#a45100;font-weight:bold}.empty{color:#52636b}"
        ".data{border-collapse:collapse;width:100%}.data td,.data th{padding:8px;border-bottom:1px solid #ddd;text-align:left}</style></head><body>"
        f"<h1>{safe_title}</h1><ul>{meta_rows}</ul>{section('⭐ 重心精选（全仓）', actionable_df, True)}"
        f"{section('📌 稳健参考（半仓/参考）', reference_df if reference_df is not None else actionable_df.iloc[0:0], True)}"
        f"{section('每日焦点观察（不计正式战绩）', watchlist_df, False)}{shadow_note}</body></html>"
    )


def export_picks_bom_csv(df: pd.DataFrame, path: Path) -> Path:
    """以 BOM 编码原子导出 CSV，供 Excel/WPS 正确读取中文。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            df.to_csv(stream, index=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return target
