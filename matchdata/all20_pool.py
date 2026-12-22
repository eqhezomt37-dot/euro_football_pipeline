"""ALL_20 单个决策快照的机会表与等额 1u 港水分账；不读取资产、不推算缺盘。"""
from __future__ import annotations

from decimal import Decimal, localcontext

import polars as pl

from infrastructure.contracts import assert_asof
from matchdata.odds_expand import ALL_20_MARKETS, validate_candidate_quotes
from matchdata.polars_ops import normalize_ids, parse_utc

# 市场池与价格身份是两个轴：半场让角在 Real_Asian 池，但其水是推算的。
_HANDICAPS = {"asian_handicap", "asian_handicap_half", "corner_asian", "card_asian", "corner_asian_half"}
_CORE_SOURCE = {"real_quote": "observed", "derived_star": "model_derived",
                "observed": "observed", "model_derived": "model_derived"}
_REPORT_SOURCE = {"observed": "real_quote", "model_derived": "derived_star"}
_SIDES = ("home", "away", "over", "under", "yes", "no")
_SLOT = ("fixture_id", "clock", "decision_at", "market", "period", "line_quarters")
_ORIGIN = ("source", "bookmaker", "source_quote_id")
_PROOF = ("available_at", "kickoff_at")
_PRICE = pl.Decimal(precision=38, scale=18)


def _sides(market: str) -> tuple[str, str]:
    if market == "btts":
        return "yes", "no"
    return ("home", "away") if market in _HANDICAPS else ("over", "under")


def _pool_tag():
    market = pl.col("market")
    return (pl.when(market == "btts").then(pl.lit("BTTS_Pool"))
            .when((pl.col("price_source") == "model_derived") & (market != "corner_asian_half"))
            .then(pl.lit("Derived_Star")).otherwise(pl.lit("Real_Asian")).alias("pool_tag"))


def _schema(frame, required):
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"缺字段: {sorted(missing)}")


def _text(frame, name):
    col = frame[name]
    if (col.dtype != pl.String or col.null_count() or (col.str.strip_chars() != col).any()
            or (col.str.len_chars() == 0).any()):
        raise ValueError(f"{name}: 需要非空规范文本")


def _validated(frame, mode):
    _schema(frame, (*_SLOT, *_ORIGIN, *_PROOF, "price_source"))
    frame = normalize_ids(frame, *[c for c in ("fixture_id", "match_id") if c in frame.columns])
    if "match_id" in frame.columns and not frame["match_id"].equals(frame["fixture_id"]):
        raise ValueError("match_id / fixture_id 冲突")
    for name in ("clock", "market", "period", "source", "source_quote_id", "price_source"):
        _text(frame, name)
    if "market_key" in frame.columns and not frame["market_key"].equals(frame["market"]):
        raise ValueError("market_key / market 冲突")
    if not frame["price_source"].is_in(list(_CORE_SOURCE)).all():
        raise ValueError("未知 price_source")
    frame = frame.with_columns(pl.col("price_source").replace_strict(_CORE_SOURCE))
    validate_candidate_quotes(frame, mode=mode)
    # 真盘必须有庄家；理论价的身份来自公式来源和版本报价 ID，不编造庄家。
    book = frame["bookmaker"]
    if book.dtype not in (pl.String, pl.Null):
        raise ValueError("bookmaker 非法")
    frame = frame.with_columns(pl.col("bookmaker").cast(pl.String))
    if frame.filter(((pl.col("price_source") == "observed") & pl.col("bookmaker").is_null())
                    | (pl.col("bookmaker") == "") | (pl.col("bookmaker").str.strip_chars() != pl.col("bookmaker"))).height:
        raise ValueError("bookmaker 无来源")
    frame = frame.with_columns(_pool_tag(), pl.col("price_source").alias("price_origin"))
    if "structural_valid" in frame.columns and (frame["structural_valid"].dtype != pl.Boolean
            or frame["structural_valid"].null_count() or not frame["structural_valid"].all()):
        raise ValueError("拒绝有异常标记的报价")
    if "validation_flags" in frame.columns and (
            frame["validation_flags"].null_count() or (frame["validation_flags"].list.len() != 0).any()):
        raise ValueError("报价 validation_flags 非空")
    if "pool_mode" in frame.columns and (
            frame["pool_mode"].null_count() or not (frame["pool_mode"] == mode).all()):
        raise ValueError("历史复刻与研究池不得混账")
    if not (frame["line_quarters"].dtype.is_integer() or frame["line_quarters"].dtype == pl.Null):
        raise ValueError("line_quarters 必须是整数盘口刻度")
    frame = frame.with_columns(pl.col("line_quarters").cast(pl.Int64, strict=True))
    market, line = pl.col("market"), pl.col("line_quarters")
    if mode == "historical_parity":
        # 旧冻结表以 0.5 表达 BTTS 二元事件，规范报价以 null 表达无盘口，两者不可算两次。
        frame = frame.with_columns(pl.when((market == "btts") & (line == 2)).then(None)
                                  .otherwise(line).alias("line_quarters"))
    half = market.str.ends_with("_half") | market.str.ends_with("_h1")
    if frame.filter((pl.col("period") != pl.when(half).then(pl.lit("half")).otherwise(pl.lit("full")))
                    | ((market == "btts") != line.is_null())
                    | ((~market.is_in(sorted(_HANDICAPS))) & (line < 0))).height:
        raise ValueError("盘口刻度或时段与市场矛盾")
    for col in ("decision_at", *_PROOF, *(["recorded_at"] if "recorded_at" in frame.columns else [])):
        frame = parse_utc(frame, col)
        if frame[col].null_count():
            raise ValueError(f"{col}: 缺时点证明")
    for available, decision, kickoff in frame.select("available_at", "decision_at", "kickoff_at").unique().iter_rows():
        assert_asof(available_at=available, decision_at=decision, kickoff_at=kickoff)
    if "recorded_at" in frame.columns and frame.filter(pl.col("recorded_at") > pl.col("available_at")).height:
        raise ValueError("报价发生时间晚于可用时间")
    return frame.with_columns(pl.col("price_source").replace_strict(_REPORT_SOURCE), pl.lit(mode).alias("pool_mode"))


def _decimal(value, minimum):
    # 不把字符串/空水位自动变成 0，不舍入超过可表示精度的理论价。
    if isinstance(value, bool) or not isinstance(value, (Decimal, float, int)):
        raise ValueError("赔率必须是数值")
    value = Decimal(str(value))
    if not value.is_finite() or value <= minimum or value >= 10 ** 15:
        raise ValueError("赔率非有限或超出支持范围")
    with localcontext() as ctx:
        ctx.prec = 50
        if value != value.quantize(Decimal("1e-18")):
            raise ValueError("赔率精度不可无损表示")
    return value


def build_all20_pool(quotes: pl.DataFrame, *, mode: str = "research_all_20") -> pl.DataFrame:
    """输入冻结双边宽报价（*_decimal），拆成两方向；不凭市场名称补造来源或水位。

    多庄/多版本须先在上游按冻结规则取证择价；同一机会键重复直接拒收，不随行序择一。
    理论价需提供推算引擎及版本报价 ID；其 available_at 须由上游证明。
    historical_parity 是独立只读历史口径，额外容许显式无盘口的 BTTS。
    """
    frame = _validated(quotes, mode)
    if frame.select(pl.struct(list(_SLOT)).is_duplicated().any()).item():
        raise ValueError("重复机会键；先在上游固定来源与单一报价版本")
    cols = [*_SLOT, *_ORIGIN, *_PROOF, "price_source", "price_origin", "pool_tag", "pool_mode"]
    cols.extend(c for c in ("match_id", "recorded_at") if c in frame.columns)
    sides, prices = [], []
    for row in frame.iter_rows(named=True):
        pair = _sides(row["market"])
        if any(row.get(s + "_decimal") is not None for s in _SIDES if s not in pair):
            raise ValueError("双边报价含该市场以外的方向")
        for side in pair:
            price = _decimal(row.get(side + "_decimal"), 1)
            sides.append(side)
            with localcontext() as ctx:
                ctx.prec = 50
                prices.append(price - 1)
    # 复用 Polars 原生列，避免拼接过程将大 ID 途经 float 或平台 int。
    return frame.select(cols)[[i for i in range(frame.height) for _ in range(2)], :].with_columns(
        pl.Series("direction", sides, dtype=pl.String), pl.Series("hk", prices, dtype=_PRICE),
    ).sort(*_SLOT, "direction")


def water_ledgers(settled: pl.DataFrame, *, mode: str = "research_all_20") -> dict:
    """已选且成熟的方向行 + settlement=FW/HW/P/HL/FL；等额平注，不将理论价当实际成交。"""
    _schema(settled, ["direction", "hk", "settlement", "pool_mode"])
    data = _validated(settled, mode)
    if data.select(pl.struct([*_SLOT, "direction"]).is_duplicated().any()).item():
        raise ValueError("同一方向机会不可结算两次")
    book = {s: {"rows": 0, "hk_units": Decimal(0)} for s in ("real_quote", "derived_star", "total")}
    with localcontext() as ctx:
        ctx.prec = 60
        for market, side, source, hk, outcome in data.select(
                "market", "direction", "price_source", "hk", "settlement").iter_rows():
            if side not in _sides(market) or outcome not in ("FW", "HW", "P", "HL", "FL"):
                raise ValueError("方向或五档结算缺失/非法")
            hk = _decimal(hk, 0)
            pnl = {"FW": hk, "HW": hk / 2, "P": Decimal(0), "HL": Decimal("-0.5"), "FL": Decimal(-1)}[outcome]
            for key in (source, "total"):
                book[key]["rows"] += 1
                book[key]["hk_units"] += pnl
    return book
