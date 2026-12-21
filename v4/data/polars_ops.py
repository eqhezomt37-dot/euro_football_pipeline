"""V4 跨引擎的纯 Polars 算子；不读取数据库、不依赖现役入口。"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields
from decimal import Decimal

import polars as pl

from v4.infrastructure.contracts import CandidateKey

UTC_US = pl.Datetime("us", "UTC")
CONTRACT_KEYS = tuple(field.name for field in fields(CandidateKey))
_TIMESTAMP = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}:[0-5][0-9](?:\.[0-9]{1,6}0*)?(?:Z|[+-][0-9]{2}:[0-9]{2})$"


def normalize_ids(frame: pl.DataFrame, *columns: str) -> pl.DataFrame:
    """只接受来源已确认的正整数或数字串；保留 Null，不猜测修复旧负值。"""
    normalized = []
    for name in columns:
        values = frame[name]
        if values.dtype == pl.String:
            if (~values.str.contains(r"^[1-9][0-9]*$")).any():
                raise ValueError(f"{name}: noncanonical ID")
        elif not (values.dtype.is_integer() or values.dtype == pl.Null):
            raise ValueError(f"{name}: expected integer IDs, not {values.dtype}")
        values = values.cast(pl.Int64, strict=True)
        if (values <= 0).any():
            raise ValueError(f"{name}: expected positive Int64 IDs")
        normalized.append(values)
    return frame.with_columns(normalized)


def parse_utc(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """归一到 CandidateKey 的微秒精度；不猜时区、不截掉有效精度。"""
    values = frame[column]
    dtype = values.dtype
    if dtype == pl.String:
        if (~values.str.contains(_TIMESTAMP)).any():
            raise ValueError(f"{column}: expected explicit UTC offset and microsecond precision")
        values = values.str.replace(" ", "T").str.to_datetime(
            "%Y-%m-%dT%H:%M:%S%.f%#z", time_unit="us", time_zone="UTC", strict=True,
        )
    elif isinstance(dtype, pl.Datetime) and dtype.time_zone is not None:
        original = values
        values = values.cast(UTC_US, strict=True)
        if not values.cast(dtype, strict=True).equals(original):
            raise ValueError(f"{column}: UTC conversion would lose precision")
    elif dtype == pl.Null:
        values = values.cast(UTC_US)
    else:
        raise ValueError(f"{column}: expected explicitly zoned timestamps")
    return frame.with_columns(values)


def line_quarters(line: pl.Series) -> pl.Series:
    """精确盘口刻度：四分之一线乘 4，和 CandidateKey 对齐；不做舍入。"""
    dtype = line.dtype
    if dtype.is_integer():
        values = line.cast(pl.Int64, strict=True)
        if ((values < -(2**61)) | (values >= 2**61)).any():
            raise ValueError("line: quarters exceed Int64")
        ticks = values * 4
    elif dtype.is_float():
        # 二进制浮点乘 4 不四舍五入到整数；先变宽避免 Float32 乘法溢出。
        ticks = line.cast(pl.Float64) * 4
        if ((~ticks.is_finite()) | (ticks != ticks.floor())
                | (ticks < -float(2**63)) | (ticks >= float(2**63))).any():
            raise ValueError("line: expected exact finite quarter-line")
    elif isinstance(dtype, pl.Decimal):
        # 合法刻度最多两位小数；精确往返检验后再缩小精度，避免 Decimal(38,38) 乘法溢出。
        exact = line.cast(pl.Decimal(38, 2), strict=True)
        if not exact.cast(dtype, strict=True).equals(line):
            raise ValueError("line: expected exact decimal quarter-line")
        if ((exact < Decimal("-2305843009213693952"))
                | (exact > Decimal("2305843009213693951.75"))).any():
            raise ValueError("line: quarters exceed Int64")
        ticks = exact * 4
        if (ticks != ticks.floor()).any():
            raise ValueError("line: expected exact decimal quarter-line")
    elif dtype == pl.Null:
        ticks = line
    else:
        raise ValueError("line: expected numeric quarter-line or Null")
    return ticks.cast(pl.Int64, strict=True).rename("line_quarters")


def _quote_keys(frame: pl.DataFrame) -> pl.DataFrame:
    frame = parse_utc(normalize_ids(frame, "fixture_id"), "decision_at")
    if "line_quarters" in frame.columns:
        raise ValueError("pass raw line only; do not combine with line_quarters")
    frame = frame.with_columns(line_quarters(frame["line"])).drop("line")
    for name in CONTRACT_KEYS:
        if name == "line_quarters":
            continue
        values = frame[name]
        if values.null_count():
            raise ValueError(f"{name}: contract key cannot be Null")
        if name not in ("fixture_id", "decision_at") and (
            values.dtype != pl.String
            or (values.str.strip_chars() != values).any()
            or (values.str.len_chars() == 0).any()
        ):
            raise ValueError(f"{name}: expected canonical non-empty key")
    if frame.select(pl.struct(CONTRACT_KEYS).is_duplicated().any()).item():
        raise ValueError("duplicate contract key")
    return frame


def join_quote_values(
    left: pl.DataFrame,
    right: pl.DataFrame,
    *,
    values: Sequence[str],
    unlined_markets: Sequence[str] = (),
) -> pl.DataFrame:
    """在已准入的单快照、单口径资产中按完整合约键关联，保留左序与缺失。

    两侧均使用 CandidateKey 对应列及原始 line；输出用 line_quarters 代表 line。
    默认 Null 盘口不连。只有明确应无盘口的市场才能列入 unlined_markets。
    本函数不做时点筛选、报价合法性判断或跨来源/快照择优。若要区分匹配后的空值与
    没有匹配，右侧应提供非空的记录标识作为 payload。
    """
    if not values or len(set(values)) != len(values) or (
        set(values) & (set(left.columns) | set(CONTRACT_KEYS) | {"line"})
    ):
        raise ValueError("select distinct right payload columns with no key/left overlap")
    if "line_quarters" in right.columns:
        raise ValueError("pass raw line only; do not combine with line_quarters")
    lhs = _quote_keys(left)
    rhs = _quote_keys(right.select("line", *[k for k in CONTRACT_KEYS if k != "line_quarters"], *values))
    if unlined_markets:
        # 仅这些已登记市场允许空盘口相等；同表其他市场的缺盘口仍不连接。
        rhs = rhs.filter(pl.col("line_quarters").is_not_null() | pl.col("market").is_in(unlined_markets))
    return lhs.join(
        rhs, on=list(CONTRACT_KEYS), how="left", validate="1:1",
        nulls_equal=bool(unlined_markets), maintain_order="left",
    )


def aggregate_numeric(frame: pl.DataFrame, *, by: Sequence[str], value: str) -> pl.DataFrame:
    """按首次出现顺序汇总；0 有效，Null / NaN 不进分母，全缺失不伪造 0。"""
    dtype = frame.schema[value]
    if dtype == pl.Null:
        expr = pl.col(value).cast(pl.Float64)
    elif dtype.is_float():
        if frame.select(pl.col(value).is_infinite().any()).item():
            raise ValueError(f"{value}: infinite data is not a missing value")
        expr = pl.col(value).fill_nan(None)
    elif dtype.is_numeric():
        expr = pl.col(value)
    else:
        raise ValueError(f"{value}: numeric aggregation requires a numeric column")
    count = expr.count()
    return frame.group_by(*by, maintain_order=True).agg(
        pl.len().alias("n_rows"), count.alias("n_values"),
        pl.when(count > 0).then(expr.sum()).alias("sum"),
        expr.mean().alias("mean"),
    )
