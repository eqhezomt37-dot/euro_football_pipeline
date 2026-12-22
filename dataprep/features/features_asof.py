"""V4 历史特征工厂：先按决策时点截断原始完赛事实，再计算滚动特征。"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Mapping

import polars as pl

from dataprep.clock import utc_time
from dataprep.features.feature_registry import LabelReadySource

_EV11 = ("ev11_rate_edge", "ev11_r5_edge", "ev11_h1_ratio_edge", "ev11_late_push_edge", "sos_edge_all", "has_ev11_mask")
_SCHEDULE = ("rest_days_dir", "games_7d_dir", "games_14d_dir", "sandwich_euro_dir")
_ARCHIVE = ("new_coach_w5_dir", "continuity_w_dir", "fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir")


def _utc_column(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    """将带时区时间统一转 UTC；拒绝无时区时间，避免机器本地时区参与。"""
    if column not in frame.columns:
        raise ValueError(f"missing timestamp column: {column}")
    dtype = frame.schema[column]
    if dtype == pl.String:
        return frame.with_columns(pl.col(column).str.to_datetime(time_zone="UTC", strict=True))
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            raise ValueError(f"{column} must be timezone-aware")
        return frame.with_columns(pl.col(column).dt.convert_time_zone("UTC"))
    raise ValueError(f"{column} must be an ISO timestamp or Datetime")


def _with_history_readiness(fixtures: pl.DataFrame) -> pl.DataFrame:
    """只规范化成熟时钟与既有来源标识，不替单行/批量路径选择历史样本。"""
    required = {"fixture_id", "kickoff_utc", "status"}
    if not required.issubset(fixtures.columns):
        raise ValueError(f"fixtures missing columns: {sorted(required - set(fixtures.columns))}")
    source = fixtures.with_columns(pl.col("fixture_id").cast(pl.Int64, strict=True))
    source = _utc_column(source, "kickoff_utc")
    source = source.with_columns((pl.col("kickoff_utc") + pl.duration(minutes=150)).alias("history_ready_at"))
    # 可选显式结束时间只会推迟成熟时刻，不会降低 150 分钟硬下界。
    provenance = pl.lit(LabelReadySource.FLOOR_150MIN_PROXY.value)
    if "actual_end_at" in source.columns and source.schema["actual_end_at"] != pl.Null:
        source = _utc_column(source, "actual_end_at")
        source = source.with_columns(pl.max_horizontal("history_ready_at", "actual_end_at").alias("history_ready_at"))
        provenance = pl.when(pl.col("actual_end_at").is_not_null()).then(
            pl.lit(LabelReadySource.EXPLICIT_END_TS.value)).otherwise(provenance)
    return source.with_columns(provenance.alias("history_ready_source"))


def _readiness_summary(count: int, proxy_count: int) -> str:
    if not count:
        return LabelReadySource.UNKNOWN.value
    return (LabelReadySource.FLOOR_150MIN_PROXY if proxy_count else LabelReadySource.EXPLICIT_END_TS).value


def truncate_history(fixtures: pl.DataFrame, decision_at: datetime) -> tuple[pl.DataFrame, str]:
    """严格首步截断：每场历史的成熟时间为 kickoff + 150 分钟硬下界。"""
    cutoff = utc_time(decision_at, "decision_at")
    source = _with_history_readiness(fixtures)
    # 必须先做原始事实截断；后续所有聚合只接收这张表。
    eligible = source.filter((pl.col("status") == "finished") & (pl.col("history_ready_at") <= pl.lit(cutoff)))
    return eligible, _readiness_summary(eligible.height, (eligible["history_ready_source"] == LabelReadySource.FLOOR_150MIN_PROXY.value).sum())


def _archive_values(records: pl.DataFrame | None, decision_at: datetime) -> dict[str, float | str]:
    """归档代理只接收决策日前一日及更早的记录。"""
    result: dict[str, float | str] = {name: 0.0 for name in _ARCHIVE}
    if records is None or records.is_empty():
        return {**result, "archive_provenance": "KNOWN_ARCHIVE_PROXY"}
    cutoff = utc_time(decision_at, "decision_at") - timedelta(days=1)
    records = _utc_column(records, "recorded_at")
    records = records.filter(pl.col("recorded_at") <= pl.lit(cutoff)).sort("recorded_at")
    if not records.is_empty():
        for name in _ARCHIVE:
            if name in records.columns:
                result[name] = float(records[name][-1] or 0.0)
    result["archive_provenance"] = "KNOWN_ARCHIVE_PROXY"
    return result


def build_asof_features(
    fixtures: pl.DataFrame,
    *,
    target_fixture_id: int,
    decision_at: datetime,
    event_metrics: pl.DataFrame | None = None,
    archive_records: pl.DataFrame | None = None,
) -> dict[str, object]:
    """按决策时点计算单场方向特征；event_metrics 是原始比赛级指标，不能是终盘目标行。"""
    cutoff = utc_time(decision_at, "decision_at")
    fixture_id = int(target_fixture_id)
    if fixture_id <= 0 or fixture_id >= 2**63:
        raise ValueError("target_fixture_id must fit positive Int64")
    target = fixtures.filter(pl.col("fixture_id").cast(pl.Int64, strict=True) == fixture_id)
    if target.height != 1:
        raise ValueError("target fixture must appear exactly once")
    target = _utc_column(target, "kickoff_utc")
    target_row = target.row(0, named=True)
    # 特征截断的唯一入口；以下历史统计不再访问 fixtures 原表。
    history, label_source = truncate_history(fixtures, cutoff)
    home, away = target_row.get("home_team"), target_row.get("away_team")
    values: dict[str, object] = {name: 0.0 for name in (*_SCHEDULE, *_EV11)}
    schedule: dict[str, dict[str, object]] = {}
    for team in (home, away):
        if not team or "home_team" not in history.columns or "away_team" not in history.columns:
            schedule[team] = {"rest": 7.0, "7d": 0.0, "14d": 0.0}
            continue
        past = history.filter(((pl.col("home_team") == team) | (pl.col("away_team") == team)) & (pl.col("kickoff_utc") < target_row["kickoff_utc"]))
        days = [(target_row["kickoff_utc"] - stamp).total_seconds() / 86400.0 for stamp in past["kickoff_utc"].to_list()] if past.height else []
        schedule[team] = {"rest": min(14.0, float(min(days))) if days else 7.0,
                          "7d": float(sum(day <= 7.5 for day in days)),
                          "14d": float(sum(day <= 14.5 for day in days))}
    hs, aw = schedule.get(home, {"rest": 7.0, "7d": 0.0, "14d": 0.0}), schedule.get(away, {"rest": 7.0, "7d": 0.0, "14d": 0.0})
    values.update(rest_days_dir=float(hs["rest"]) - float(aw["rest"]),
                  games_7d_dir=float(hs["7d"]) - float(aw["7d"]),
                  games_14d_dir=float(hs["14d"]) - float(aw["14d"]), sandwich_euro_dir=0.0)
    if event_metrics is not None and not event_metrics.is_empty():
        # 明确先按历史 fixture id 半连接；不会把目标赛或未来事件纳入滚动窗口。
        eligible_ids = history.select("fixture_id")
        metrics = event_metrics.with_columns(pl.col("fixture_id").cast(pl.Int64, strict=True)).join(eligible_ids, on="fixture_id", how="inner")
        if metrics.height:
            rate_columns = [c for c in ("h_g90", "a_g90", "h_c90", "a_c90", "h_k90", "a_k90") if c in metrics.columns]
            for c in rate_columns:
                metrics = metrics.with_columns(pl.col(c).cast(pl.Float64, strict=False))
            # 逐队提取已截断比赛指标，目标队只看其自身历史；全局联赛均值不能冒充球队状态。
            if {"home_team", "away_team"}.issubset(metrics.columns):
                team_keys = history.select("fixture_id", "kickoff_utc", "home_team", "away_team").rename({"kickoff_utc": "fixture_kickoff_utc"})
                metrics = metrics.join(team_keys, on="fixture_id", how="inner", suffix="_fixture").sort("fixture_kickoff_utc")
                def team_values(team: str, home_metric: str, away_metric: str) -> list[float]:
                    if home_metric not in metrics.columns or away_metric not in metrics.columns:
                        return []
                    rows = metrics.filter((pl.col("home_team_fixture") == team) | (pl.col("away_team_fixture") == team))
                    return rows.select(pl.when(pl.col("home_team_fixture") == team).then(pl.col(home_metric)).otherwise(pl.col(away_metric)).cast(pl.Float64).alias("value"))["value"].drop_nulls().to_list()
                hg, ag = team_values(home, "h_g90", "a_g90"), team_values(away, "h_g90", "a_g90")
                if hg and ag:
                    values["ev11_rate_edge"] = sum(hg) / len(hg) - sum(ag) / len(ag)
                    values["ev11_r5_edge"] = sum(hg[-5:]) / len(hg[-5:]) - sum(ag[-5:]) / len(ag[-5:])
                    values["has_ev11_mask"] = 1.0
                hh, ah = team_values(home, "h_h1_ratio", "a_h1_ratio"), team_values(away, "h_h1_ratio", "a_h1_ratio")
                if hh and ah:
                    values["ev11_h1_ratio_edge"] = sum(hh) / len(hh) - sum(ah) / len(ah)
                hl, al = team_values(home, "h_late_cor", "a_late_cor"), team_values(away, "h_late_cor", "a_late_cor")
                if hl and al:
                    values["ev11_late_push_edge"] = sum(hl) / len(hl) - sum(al) / len(al)
                hsos, asos = team_values(home, "h_sos", "a_sos"), team_values(away, "h_sos", "a_sos")
                if hsos and asos:
                    values["sos_edge_all"] = sum(hsos) / len(hsos) - sum(asos) / len(asos)
    values["label_ready_source"] = label_source
    values.update(_archive_values(archive_records, cutoff))
    values["history_fixture_ids"] = history["fixture_id"].to_list()
    values["decision_at"] = cutoff
    return values


def feature_metadata() -> Mapping[str, object]:
    """记录哪些输入仍是历史归档近似，供 M3.03 做消融裁决。"""
    return {"archive_features": _ARCHIVE, "archive_provenance": "KNOWN_ARCHIVE_PROXY",
            "history_ready_rule": "kickoff_utc + 150min <= decision_at",
            "label_ready_source_without_actual_end_at": LabelReadySource.FLOOR_150MIN_PROXY.value}
