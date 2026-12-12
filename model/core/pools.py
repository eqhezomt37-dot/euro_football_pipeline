"""选单池过滤与推荐单挑选规则。"""
from __future__ import annotations

import pandas as pd
import numpy as np


POOL_ALIASES = {
    "主流盘口池": "Real_Asian",
    "10池": "Real_Asian",
    "18池": "excl_corner_hcap",
    "20池": "all_20",
    "可下单真报价池": "Real_Executable",
    "双方进球池": "BTTS_Pool",
    "单队盘口池": "Derived_Star",
}


def paired_hk_odds(
    frame: pd.DataFrame,
    keys: tuple[str, ...] = ("pair_id",),
    *,
    exact_quote: bool = False,
) -> pd.Series:
    """按完整合同配对互补方向；对侧缺失、非正或非有限时保留为空。"""
    odds = frame["hk_odds"] if exact_quote else pd.to_numeric(frame["hk_odds"], errors="coerce")
    contract_keys = list(dict.fromkeys([*keys, *(c for c in ("market_key", "mcat", "kind", "is_half", "snapshot_id") if c in frame and c not in keys)]))
    group_keys = []
    for key in contract_keys:
        col_s = frame[key]
        if key == "snapshot_id":
            # 可选 snapshot_id 允许全空配对，但绝不跨不同非空 snapshot_id 混配。
            col_s = col_s.astype(object).where(col_s.notna(), "__NO_SNAPSHOT__")
        group_keys.append(col_s)
    if "line" in frame:
        contract_line = pd.to_numeric(frame["line"], errors="coerce")
        if "kind" in frame and "side_tag" in frame:
            away_hcap = frame["kind"].eq("hcap") & frame["side_tag"].isin(("away", "客"))
            contract_line = contract_line.where(~away_hcap, -contract_line)
        group_keys.append(contract_line.rename("_contract_line"))
    if exact_quote:
        # 旧 OOF 自连接会配对缺失分组键。分类列转为普通分组键后也保留该行为。
        group_keys = [key.astype(object, copy=False) for key in group_keys]
    pairs = odds.groupby(group_keys, sort=False, dropna=not exact_quote)
    paired = pairs.transform("size").eq(2)
    opposite = pairs.shift().combine_first(pairs.shift(-1)).where(paired).astype(float)
    if "side_tag" in frame:
        complements = {"over": "under", "under": "over", "大": "小", "小": "大",
                       "home": "away", "away": "home", "主": "客", "客": "主"}
        side_peer = frame["side_tag"].groupby(group_keys, sort=False, dropna=not exact_quote).shift().combine_first(
            frame["side_tag"].groupby(group_keys, sort=False, dropna=not exact_quote).shift(-1))
        valid_side = frame["side_tag"].map(complements).eq(side_peer)
        opposite = opposite.where(valid_side)
    valid_price = np.isfinite(pd.to_numeric(opposite, errors="coerce")) & (pd.to_numeric(opposite, errors="coerce") > 0)
    return opposite.where(valid_price)


def filter_pool(df: pd.DataFrame, pool_name: str = "PoolB_real_excl_card_hcap") -> pd.DataFrame:
    """按标准研究/实盘口径筛选候选盘口池（同时兼容 v1 与 v2 三池）。"""
    pool_name = POOL_ALIASES.get(pool_name, pool_name)
    observed = df.get("price_origin", pd.Series("observed", index=df.index)).ne("model_derived")
    if "pool_tag" in df:
        observed &= df["pool_tag"].ne("Derived_Star")
    is_half_col = df["is_half"].astype(int) if "is_half" in df else pd.Series(0, index=df.index)
    if pool_name == "PoolB_real_excl_card_hcap":
        mask = (df["is_star"] == 0) & ~((df["mcat"] == "card") & (df["kind"] == "hcap"))
    elif pool_name == "PoolB_totals_only":
        mask = (df["is_star"] == 0) & (df["mcat"].isin(["corner", "goal"])) & (df["kind"] == "total")
    elif pool_name == "PoolA_excl_card_hcap":
        mask = ~((df["mcat"] == "card") & (df["kind"] == "hcap"))
    elif pool_name == "PoolA_clean":
        mask = ~((df["mcat"] == "card") & (df["kind"].isin(["hcap", "team_total"])))
    elif pool_name == "Real_Asian":
        # 主流盘口池包含 9 个真报价主盘及半场主让角*。
        mask = (df["kind"] != "btts") & (
            ((df["is_star"] == 0) & observed)
            | ((df["mcat"] == "corner") & (df["kind"] == "hcap") & (is_half_col == 1))
        )
    elif pool_name == "Real_Executable":
        # 可下单池只接受真实报价，严格排除模型推导盘。
        mask = (df["is_star"] == 0) & observed & (df["kind"] != "btts")
    elif pool_name == "Real_Asian_excl_card_hcap":
        mask = (
            (df["kind"] != "btts")
            & ~((df["mcat"] == "card") & (df["kind"] == "hcap"))
            & (
                ((df["is_star"] == 0) & observed)
                | ((df["mcat"] == "corner") & (df["kind"] == "hcap") & (is_half_col == 1))
            )
        )
    elif pool_name == "Real_Totals_Only":
        # 真盘纯大小球/大小角/大小牌
        mask = (df["is_star"] == 0) & observed & (df["kind"] == "total")
    elif pool_name == "BTTS_Pool":
        mask = df["kind"] == "btts"
    elif pool_name == "Derived_Star":
        mask = df["kind"] == "team_total"
    elif pool_name == "all_20":
        return pd.concat([filter_pool(df, "Real_Asian"), filter_pool(df, "Derived_Star")], ignore_index=True)
    elif pool_name == "excl_corner_hcap":
        # 18 池主攻口径：all_20 去掉全场让角与半场主让角*。
        base = filter_pool(df, "all_20")
        return base[~((base["mcat"] == "corner") & (base["kind"] == "hcap"))].copy()
    elif pool_name == "All":
        return df.copy()
    else:
        raise ValueError(f"未知候选池: {pool_name}")
    return df[mask].copy()


def apply_execution_policy(
    df: pd.DataFrame,
    min_hk: float | None = 0.76,
    allow_quarter_shift: bool = False,
    hk_col: str = "hk_odds",
    mode: str | None = None,
    require_quote_meta: bool = False,
    allow_derived_official: bool = False,
    decision_time=None,
    max_quote_age_hours: float = 36.0,
) -> pd.DataFrame:
    """按真实主盘、真实替代线或显式理论退档执行，并标记报价来源。"""
    mode = mode or "orig_main"
    if mode not in {"orig_main", "theoretical_shift", "real_alt_quote"}:
        raise ValueError(f"未知执行模式: {mode}")
    out = df.copy()
    if len(out) == 0:
        out["quote_basis"] = pd.Series(dtype="object")
        return out

    exec_hk = out[hk_col].astype(float) if hk_col in out.columns else pd.Series(float("nan"), index=out.index)
    out["exec_hk"] = exec_hk
    out["exec_line"] = out["line"] if "line" in out.columns else None
    out["is_shifted"] = 0
    out["quote_basis"] = "real_main"
    derived = out.get("price_origin", pd.Series("", index=out.index)).eq("model_derived")
    if "is_star" in out:
        derived |= pd.to_numeric(out["is_star"], errors="coerce").eq(1)
    if "pool_tag" in out:
        derived |= out["pool_tag"].eq("Derived_Star")
    out["price_origin"] = np.where(derived, "model_derived", "observed")

    if require_quote_meta:
        # 严格真实报价池排除推测盘，并在来源字段存在时拒绝缺少来源的报价。
        if "is_star" in out:
            out = out[out["is_star"].eq(0)].copy()
        out = out[out["price_origin"].eq("observed")].copy()
        # 替代报价 ID 全空表示没有可执行替代报价，沿用空池语义。
        if (mode == "real_alt_quote" and "alt_quote_id" in out
                and not out["alt_quote_id"].fillna("").astype(str).str.strip().ne("").any()):
            out = out.iloc[0:0].copy()
        if len(out) == 0:
            out["quote_basis"] = pd.Series(dtype="object")
            return out.reset_index(drop=True)
        source_id = "alt_quote_id" if mode == "real_alt_quote" else "quote_id"
        source_time = "alt_quote_time" if mode == "real_alt_quote" else "quote_time"
        required_cols = (source_id, "quote_source", "bookmaker")
        missing = [col for col in required_cols if col not in out.columns]
        if missing:
            raise ValueError(f"严格报价模式缺少必填元信息列: {missing}")
        for col in required_cols:
            out = out[out[col].notna() & out[col].astype(str).str.strip().ne("")].copy()

    main_quote_time = out["quote_time"].copy() if "quote_time" in out else pd.Series(pd.NaT, index=out.index)
    valid_alt = pd.Series(False, index=out.index)
    if mode == "real_alt_quote":
        if not {"alt_hk", "alt_line"}.issubset(out.columns):
            raise ValueError("real_alt_quote 需要真实替代线报价列 alt_hk 和 alt_line")
        valid_alt = out["alt_hk"].notna() & out["alt_line"].notna()
        if "alt_quote_id" in out:
            valid_alt &= out["alt_quote_id"].notna() & out["alt_quote_id"].astype(str).str.strip().ne("")
        # 无替代报价的候选保留真实主盘口径，避免把缺价行伪装成替代线。
        out.loc[valid_alt, "exec_hk"] = out.loc[valid_alt, "alt_hk"].astype(float)
        out.loc[valid_alt, "exec_line"] = out.loc[valid_alt, "alt_line"]
        out.loc[valid_alt, "quote_basis"] = "real_alt"
        out.loc[valid_alt, "is_shifted"] = (out.loc[valid_alt, "alt_line"] != out.loc[valid_alt, "line"]).astype(int)
        if "alt_quote_id" in out:
            out.loc[valid_alt, "quote_id"] = out.loc[valid_alt, "alt_quote_id"]
        if "alt_quote_time" in out:
            out.loc[valid_alt, "quote_time"] = out.loc[valid_alt, "alt_quote_time"]
        shifted_mask = valid_alt & (out["alt_line"] != out["line"]) if "line" in out else valid_alt
        # 换线后缺失的新线标签必须清空，避免错误沿用主盘结算。
        for col in ("y_win", "y_unb", "y_push", "unit"):
            alt_col = f"alt_{col}"
            if col in out:
                if alt_col in out:
                    out.loc[shifted_mask, col] = out.loc[shifted_mask, alt_col]
                    same_line_alt = valid_alt & ~shifted_mask & out[alt_col].notna()
                    out.loc[same_line_alt, col] = out.loc[same_line_alt, alt_col]
                else:
                    out.loc[shifted_mask, col] = np.nan

    if require_quote_meta:
        # 回退主盘的行必须按主盘 quote_time 核验，严禁借用替代线 alt_quote_time 放行过期/未来主盘。
        if mode == "real_alt_quote":
            alt_t = out["alt_quote_time"] if "alt_quote_time" in out else pd.Series(pd.NaT, index=out.index)
            source_values = alt_t.where(valid_alt, main_quote_time)
        else:
            source_values = main_quote_time
        parsed_time = pd.to_datetime(source_values, utc=True, errors="coerce")
        if decision_time is None:
            out["quote_time_status"] = np.where(parsed_time.notna(), "unverified_missing_decision_time",
                                                 "unverified_missing_quote_time")
        else:
            decision = pd.to_datetime(decision_time, utc=True, errors="coerce")
            age = decision - parsed_time
            valid_time = parsed_time.notna() & (not pd.isna(decision))
            valid_time &= (age >= pd.Timedelta(0)) & (age <= pd.Timedelta(hours=float(max_quote_age_hours)))
            out["quote_time_status"] = np.where(valid_time, "verified", "unverified_time")

    if mode == "theoretical_shift" and "shift_hk" in out:
        # 理论退档只按显式模式请求，且不把估算水位标成真实可下单报价。
        thresh = float(min_hk) if min_hk is not None else -1.0
        shift_ok = out["shift_hk"].notna() & (out["shift_hk"].astype(float) >= thresh)
        if shift_ok.any():
            out.loc[shift_ok, "exec_hk"] = out.loc[shift_ok, "shift_hk"].astype(float)
            if "shift_line" in out.columns:
                out.loc[shift_ok, "exec_line"] = out.loc[shift_ok, "shift_line"]
            for col, s_col in (
                ("y_win", "shift_y_win"),
                ("y_unb", "shift_y_unb"),
                ("y_push", "shift_y_push"),
                ("unit", "shift_unit"),
            ):
                shifted_mask = shift_ok & (out["shift_line"] != out["line"]) if "shift_line" in out and "line" in out else shift_ok
                if col in out:
                    if s_col in out:
                        out.loc[shifted_mask, col] = out.loc[shifted_mask, s_col]
                        same_line_shift = shift_ok & ~shifted_mask & out[s_col].notna()
                        out.loc[same_line_shift, col] = out.loc[same_line_shift, s_col].astype(float)
                    else:
                        out.loc[shifted_mask, col] = np.nan
            out.loc[shift_ok, "is_shifted"] = 1
            out.loc[shift_ok, "quote_basis"] = "theoretical_shift"

    if min_hk is not None:
        out = out[out["exec_hk"].notna() & (out["exec_hk"].astype(float) >= float(min_hk))].copy()
    if out.empty:
        return out.reset_index(drop=True)
    if require_quote_meta and "quote_time_status" in out:
        # 严格报价时间降级放在模式切换之后，防止 real_alt / theoretical_shift 覆盖 unverified_quote。
        unverified = out["quote_time_status"].ne("verified")
        out.loc[out["quote_time_status"].eq("unverified_time"), "quote_basis"] = "unverified_quote"
        out.loc[unverified, "decision_type"] = "watchlist_only"
        out.loc[unverified, "stake_units"] = 0.0
    derived = out["price_origin"].eq("model_derived")
    if not allow_derived_official:
        out.loc[derived, "quote_basis"] = "derived_research"
        out.loc[derived, "decision_type"] = "watchlist_only"
        out.loc[derived, "stake_units"] = 0.0
    return out.reset_index(drop=True)


def compare_adjacent_lines(
    outcomes: pd.Series | list[float],
    probabilities: pd.Series | list[float],
    line_a: float,
    hk_a: float,
    line_b: float,
    hk_b: float,
    *,
    is_handicap: bool = False,
    min_hk: float = 0.76,
    side: str = "over",
    objective: str = "unbeaten",
) -> dict:
    """同一赛果分布比较两档五档收益；默认先选不败率，再以 EV 决胜。"""
    import numpy as np

    values = np.asarray(outcomes, dtype=float)
    probs = np.asarray(probabilities, dtype=float)
    if len(values) == 0 or len(values) != len(probs) or np.any(probs < 0) or probs.sum() <= 0:
        raise ValueError("赛果与概率必须等长且概率和大于 0")
    probs = probs / probs.sum()
    side_aliases = {"over": "over", "大": "over", "home": "home", "主": "home",
                    "under": "under", "小": "under", "away": "away", "客": "away"}
    if side not in side_aliases:
        raise ValueError("side 仅支持 over/大/home/主/under/小/away/客")
    side = side_aliases[side]
    if objective not in {"unbeaten", "ev"}:
        raise ValueError("objective 仅支持 unbeaten 或 ev")

    def calc(line: float, hk: float) -> dict:
        frac = round(abs(line) % 1, 4)
        legs = (line - 0.25, line + 0.25) if min(abs(frac - 0.25), abs(frac - 0.75)) < 1e-3 else (line,)
        unit = np.zeros(len(values), dtype=float)
        for leg in legs:
            # 让球差值按主队赛果 + 盘口、客队盘口 - 赛果计算；大小球则按 over/under 反向比较赛果与盘口。
            delta = (values + leg if side == "home" else -values + leg) if is_handicap else (leg - values if side == "under" else values - leg)
            unit += np.where(delta > 1e-9, 1.0, np.where(delta < -1e-9, -1.0, 0.0)) / len(legs)
        pnl = np.where(unit > 0, unit * hk, unit)
        bins = {"full_win": unit >= .75, "half_win": (unit >= .25) & (unit < .75),
                "push": (unit > -.25) & (unit < .25), "half_loss": (unit <= -.25) & (unit > -.75),
                "full_loss": unit <= -.75}
        five_probs = {name: float(probs[mask].sum()) for name, mask in bins.items()}
        five_probs["full_loss"] += 1.0 - sum(five_probs.values())
        five_ev = {name: float(np.dot(probs[mask], pnl[mask])) for name, mask in bins.items()}
        return {"line": line, "hk": hk, "expected_unit": float(np.dot(probs, pnl)),
                "five_outcome_probabilities": five_probs, "five_outcome_expected_returns": five_ev,
                "strict_full_win_rate": float(np.dot(probs, unit >= 1)),
                "any_profit_rate": float(np.dot(probs, unit > 0)),
                "unbeaten_rate": float(np.dot(probs, unit >= 0))}

    a, b = calc(float(line_a), float(hk_a)), calc(float(line_b), float(hk_b))
    candidates = [row for row in (a, b) if row["hk"] >= min_hk]
    rank = (lambda row: (row["expected_unit"], row["unbeaten_rate"])) if objective == "ev" else (lambda row: (row["unbeaten_rate"], row["expected_unit"]))
    preferred = max(candidates, key=rank)["line"] if candidates else None
    return {"line_a": a, "line_b": b, "expected_unit_diff": a["expected_unit"] - b["expected_unit"],
            "five_outcome_expected_return_diff": {
                name: a["five_outcome_expected_returns"][name] - b["five_outcome_expected_returns"][name]
                for name in a["five_outcome_expected_returns"]
            }, "preferred_line": preferred}


def select_top_picks(
    df_scored: pd.DataFrame,
    score_col: str = "score",
    pool_name: str = "PoolB_real_excl_card_hcap",
    top_k: int = 8,
    per_match: bool = True,
) -> pd.DataFrame:
    """从打分结果中按池子规则选出头部 Top-K 推荐盘口。"""
    sub = filter_pool(df_scored, pool_name=pool_name)
    sub = sub.sort_values(score_col, ascending=False)
    if per_match:
        sub = sub.drop_duplicates("match_id", keep="first")
    return sub.head(int(top_k)).reset_index(drop=True)
