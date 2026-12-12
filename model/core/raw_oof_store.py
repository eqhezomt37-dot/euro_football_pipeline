"""V2 原始 OOF 资产及零训练融合重放。"""
from __future__ import annotations

import json
import hashlib
import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from model.core.antisym import norm_wz
from model.core.cache_store import file_sha256 as _file_sha256
from model.core.postprocess import apply_zpen


def combine_view_family_duals(
    va_df: pd.DataFrame,
    raw_duals: Mapping[tuple[str, str], np.ndarray],
    views: Sequence[str],
    family_weights: Mapping[str, float],
    ref_scales: Mapping[str, Any] | None = None,
    zpen_gamma: float = 0.0,
    mkt_zcal: bool = False,
    fallback_scale_basis: str = "va_self",
    return_bundle: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    """按 V2 顺序融合已算好的族原始对偶输出，不读取赛后标签。"""
    fw = {fam: float(weight) for fam, weight in family_weights.items() if float(weight) > 0}
    total_weight = sum(fw.values())
    if total_weight <= 0.0:
        raise ValueError("family_weights 必须包含至少一个正权重模型族")
    if len(va_df) == 0:
        if return_bundle:
            out = {key: np.array([], dtype=float) for key in (
                "score_raw_odd", "peer_score_scaled", "peer_conflict_penalty", "score_post_odd",
                "penalty_even", "family_std", "score_policy",
            )}
            out["zpen_skip_reason"] = np.array([], dtype=object)
            return out
        return np.array([], dtype=float)
    va_df = va_df.reset_index(drop=True)
    view_scores: list[np.ndarray] = []
    family_scores: dict[str, list[np.ndarray]] = {fam: [] for fam in fw}
    for view in views:
        view_score = np.zeros(len(va_df), dtype=float)
        for fam, weight in fw.items():
            dual = np.asarray(raw_duals[(view, fam)], dtype=float)
            if ref_scales:
                raw_sd = ref_scales.get("view_family_sd", {}).get(f"{view}|{fam}")
                if raw_sd is None or not np.isfinite(float(raw_sd)) or float(raw_sd) <= 0.0:
                    raise ValueError(f"缺少有效的冻结参考标尺 view_family_sd['{view}|{fam}']，拒绝静默退回预测批次标准差")
                sd = max(float(raw_sd), 1e-6)
                # v2_engine 当前固定标尺路径的历史口径为 [-3, 3]，保持 E0。
                scaled = np.clip(dual / sd, -3.0, 3.0)
            elif fallback_scale_basis == "strict":
                raise ValueError("正式模式要求提供完整冻结参考标尺 ref_scales，拒绝退回预测批次标准差")
            elif fallback_scale_basis == "va_self":
                scaled = norm_wz(dual)
            else:
                sd = max(float(np.std(dual)), 1e-6)
                scaled = np.clip(dual / sd, -3.0, 3.0)
            view_score += weight * scaled
            family_scores[fam].append(scaled)
        view_scores.append(view_score / total_weight)
    score_raw = np.mean(view_scores, axis=0)

    # 六族分歧按每族跨视角均分后的评分计算，使用与融合相同的族权重。
    fam_values = {fam: np.mean(values, axis=0) for fam, values in family_scores.items()}
    family_std = np.sqrt(sum(fw[fam] * (values - score_raw) ** 2 for fam, values in fam_values.items()) / total_weight)

    if zpen_gamma > 0:
        identity_cols = [c for c in ("match_id", "mcat", "kind", "is_half", "side_tag", "target_team", "market_key", "market") if c in va_df]
        va_z = va_df[identity_cols].copy()
        va_z["score_raw"] = score_raw
        grp_sd_map = None
        if ref_scales:
            grp_sd_map = {
                tuple(key): float(ref_scales.get("zpen_grp_sd", {}).get(tuple(key), ref_scales.get("zpen_sd", 1.0)))
                for key in zip(va_z["mcat"], va_z["kind"], va_z["is_half"].astype(int))
            }
        zpen_bundle = apply_zpen(va_z, "score_raw", gamma=zpen_gamma, grp_sd_map=grp_sd_map, return_bundle=True)
        score = zpen_bundle["score_policy"]
    else:
        score = score_raw.copy()
        zpen_bundle = {"score_policy": score, "peer_score_scaled": score.copy(),
                       "peer_conflict_penalty": np.zeros(len(score)), "skip_reason": np.full(len(score), "", dtype=object)}

    if mkt_zcal and "market_key" in va_df.columns:
        if ref_scales:
            # 冻结标尺模式下严禁按当前验证批做批内 mean/std 缩放，只使用校准留出段冻结的分盘口统计。
            mkt_stats = ref_scales.get("mkt_zcal_stats") or {}
            tmp = pd.Series(score, index=va_df.index)
            for mk, idx_m in va_df.groupby("market_key", sort=False).groups.items():
                stat = mkt_stats.get(str(mk))
                if stat and float(stat[1]) > 1e-6:
                    score[idx_m] = np.clip((tmp.loc[idx_m].values - float(stat[0])) / float(stat[1]), -3.0, 3.0)
        else:
            tmp = pd.Series(score, index=va_df.index)
            for _, idx_m in va_df.groupby("market_key", sort=False).groups.items():
                sub = tmp.loc[idx_m].values
                sd = float(np.std(sub))
                if sd > 1e-6:
                    score[idx_m] = np.clip((sub - float(np.mean(sub))) / sd, -3.0, 3.0)
    if not return_bundle:
        return score
    # 同一 pair_id 的两方向策略分数可还原后处理奇偶部；缺配对时不给出伪造偶部。
    peer_policy = np.full(len(score), np.nan, dtype=float)
    if "pair_id" in va_df:
        for indices in va_df.groupby("pair_id", sort=False, dropna=True).indices.values():
            if len(indices) == 2:
                peer_policy[indices[0]], peer_policy[indices[1]] = score[indices[1]], score[indices[0]]
    score_post_odd = (score - peer_policy) / 2.0
    penalty_even = -(score + peer_policy) / 2.0
    return {
        "score_raw_odd": score_raw,
        "peer_score_scaled": zpen_bundle["peer_score_scaled"],
        "peer_conflict_penalty": zpen_bundle["peer_conflict_penalty"],
        "score_post_odd": score_post_odd,
        "penalty_even": penalty_even,
        "family_std": family_std,
        "score_policy": score,
        "zpen_skip_reason": zpen_bundle["skip_reason"],
    }


def compute_ref_scales_from_duals(
    tail_df: pd.DataFrame,
    tail_raw_duals: Mapping[tuple[str, str], np.ndarray],
    views: Sequence[str],
    family_weights: Mapping[str, float],
    cal_rounds: Sequence[float] | None = None,
) -> dict[str, Any]:
    """仅用一次生成的校准 tail 原始输出，计算与 V2 固定标尺同构的尺度。"""
    scales: dict[str, float] = {}
    for view in views:
        for fam in family_weights:
            raw = tail_raw_duals[(view, fam)]
            scales[f"{view}|{fam}"] = max(float(np.std(raw)), 1e-6)
    oos = combine_view_family_duals(
        tail_df, tail_raw_duals, views, family_weights,
        ref_scales={"view_family_sd": scales}, zpen_gamma=0.0, mkt_zcal=False,
    )
    zpen_sd = max(float(np.std(oos)), 1e-6)
    tail_keys = list(zip(tail_df["mcat"], tail_df["kind"], tail_df["is_half"].astype(int)))
    zpen_grp_sd: dict[tuple, float] = {}
    for key in set(tail_keys):
        grp_oos = oos[np.asarray([item == key for item in tail_keys], dtype=bool)]
        grp_sd = float(np.std(grp_oos)) if len(grp_oos) >= 2 else 0.0
        zpen_grp_sd[key] = max(grp_sd, 1e-6) if grp_sd > 1e-6 else zpen_sd
    mkt_zcal_stats: dict[str, tuple[float, float]] = {}
    if "market_key" in tail_df.columns:
        oos_s = pd.Series(oos, index=tail_df.index)
        for mk, idx_m in tail_df.groupby("market_key", sort=False).groups.items():
            sub = oos_s.loc[idx_m].to_numpy(float)
            if len(sub) >= 2:
                sd = float(np.std(sub))
                if sd > 1e-6:
                    mkt_zcal_stats[str(mk)] = (float(np.mean(sub)), sd)
    return {
        "view_family_sd": scales,
        "zpen_grp_sd": zpen_grp_sd,
        "zpen_sd": zpen_sd,
        "mkt_zcal_stats": mkt_zcal_stats,
        "scale_basis": "raw_dual_oos",
        "cal_rounds": [float(x) for x in ([] if cal_rounds is None else cal_rounds)],
        "cal_rows": int(len(tail_df)),
    }


def combine_spec_component_scores(component_scores: Sequence[tuple[float, np.ndarray]]) -> np.ndarray:
    """按现有 spec bundle 的顺序对子包分数加权求平均。"""
    if not component_scores:
        return np.array([], dtype=float)
    total = sum(weight for weight, _ in component_scores)
    if total <= 0.0:
        raise ValueError("component_weights 总和必须大于 0")
    return sum(weight * score for weight, score in component_scores) / total


_META_COLUMNS = (
    "match_id", "pair_id", "mcat", "kind", "is_half", "season", "rel_round", "kickoff_utc",
    "side_tag", "target_team", "market_key", "market", "is_star", "price_origin", "line", "hk_odds", "alt_hk", "alt_line", "shift_hk", "shift_line",
    "quote_id", "quote_time", "alt_quote_id", "alt_quote_time", "quote_source", "bookmaker",
    "y_win", "y_unb", "y_push", "y_push_half", "unit", "alt_y_win", "alt_y_unb", "alt_y_push", "alt_unit",
    "shift_y_win", "shift_y_unb", "shift_y_push", "shift_unit",
)


def _safe_part(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    if not text or text in {".", ".."}:
        raise ValueError("model_name/window_id 不能为空或路径片段")
    return text


def _raw_frame(meta_df: pd.DataFrame, component_duals: Sequence[Mapping[tuple[str, str], np.ndarray]]) -> pd.DataFrame:
    identity = ("match_id", "pair_id", "mcat", "kind", "is_half", "season", "rel_round", "kickoff_utc")
    missing = set(identity) - set(meta_df.columns)
    if missing:
        raise ValueError(f"候选元数据缺少主键字段: {sorted(missing)}")
    keep = [column for column in _META_COLUMNS if column in meta_df.columns]
    raw = meta_df.loc[:, keep].reset_index(drop=True).copy()
    for comp_idx, duals in enumerate(component_duals):
        for (view, fam), values in duals.items():
            arr = np.asarray(values, dtype=np.float64)
            if len(arr) != len(raw):
                raise ValueError(f"component {comp_idx} 的 {view}/{fam} raw 长度与候选表不一致")
            raw[f"comp__{comp_idx}__{view}__{fam}"] = arr
    return raw


class RawOOFStore:
    """按 model/window 分区保存精简候选元数据与 float64 raw duals。"""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)

    def _window_dir(self, model_name: str, window_id: str) -> Path:
        return self.root_dir / _safe_part(model_name) / _safe_part(window_id)

    @staticmethod
    def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".parquet", dir=path.parent)
        os.close(fd)
        try:
            frame.to_parquet(temp_name, index=False, compression="zstd")
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def save_window_raw(
        self,
        model_name: str,
        window_id: str,
        valid_meta_df: pd.DataFrame,
        valid_component_duals: Sequence[Mapping[tuple[str, str], np.ndarray]],
        cal_meta_df: pd.DataFrame,
        cal_component_duals: Sequence[Mapping[tuple[str, str], np.ndarray]],
        metadata: Mapping[str, Any],
    ) -> None:
        """原子保存一个窗口的 valid/cal raw、组件配方和运行血缘。"""
        if len(valid_component_duals) != len(cal_component_duals):
            raise ValueError("valid/cal component 数量不一致")
        if len(metadata.get("components", [])) != len(valid_component_duals):
            raise ValueError("metadata.components 必须与 raw component 数量一致")
        required = {"views", "cal_rounds", "data_snapshot_sha", "protocol_sha", "train_cutoff_utc", "fit_count"}
        missing = required - metadata.keys()
        if missing:
            raise ValueError(f"窗口元数据缺少字段: {sorted(missing)}")
        target = self._window_dir(model_name, window_id)
        target.mkdir(parents=True, exist_ok=True)
        valid_path, cal_path = target / "valid_raw.parquet", target / "cal_tail_raw.parquet"
        self._atomic_parquet(_raw_frame(valid_meta_df, valid_component_duals), valid_path)
        self._atomic_parquet(_raw_frame(cal_meta_df, cal_component_duals), cal_path)
        # 两份 parquet 与元数据共享一代标识，并用实际字节摘要封住半写入和旧代混配。
        generation_id = uuid.uuid4().hex
        info = dict(metadata)
        info.update({"window_id": window_id, "model_name": model_name,
                     "valid_row_count": len(valid_meta_df), "cal_row_count": len(cal_meta_df),
                     "schema_ver": 2, "generation_id": generation_id,
                     "valid_raw_sha256": _file_sha256(valid_path), "cal_tail_raw_sha256": _file_sha256(cal_path)})
        fd, temp_name = tempfile.mkstemp(prefix=".metadata.", suffix=".json", dir=target)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(info, handle, ensure_ascii=False, indent=2, default=str)
            os.replace(temp_name, target / "metadata.json")
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)

    def load_window_raw(self, model_name: str, window_id: str) -> dict[str, Any]:
        target = self._window_dir(model_name, window_id)
        with (target / "metadata.json").open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        if (metadata.get("schema_ver") != 2 or not metadata.get("generation_id")
                or not metadata.get("valid_raw_sha256") or not metadata.get("cal_tail_raw_sha256")
                or any(key not in metadata for key in ("valid_row_count", "cal_row_count"))):
            raise ValueError(f"窗口 {model_name}/{window_id} metadata 缺少 schema v2 代际或 SHA-256 校验字段")
        if any(not isinstance(metadata[key], int) or metadata[key] < 0 for key in ("valid_row_count", "cal_row_count")):
            raise ValueError(f"窗口 {model_name}/{window_id} metadata 行数校验字段无效")
        paths = {"valid_raw": target / "valid_raw.parquet", "cal_tail_raw": target / "cal_tail_raw.parquet"}
        expected = {"valid_raw": metadata["valid_raw_sha256"], "cal_tail_raw": metadata["cal_tail_raw_sha256"]}
        frames = {}
        for name, path in paths.items():
            before = _file_sha256(path)
            if before != expected[name]:
                raise ValueError(f"窗口 {model_name}/{window_id} {name}.parquet SHA-256 不匹配")
            frame = pd.read_parquet(path)
            after = _file_sha256(path)
            if after != before:
                raise ValueError(f"窗口 {model_name}/{window_id} {name}.parquet 读取期间发生变化")
            count_key = "valid_row_count" if name == "valid_raw" else "cal_row_count"
            if len(frame) != metadata[count_key]:
                raise ValueError(f"窗口 {model_name}/{window_id} {name}.parquet 行数不匹配")
            frames[name] = frame
        return {"metadata": metadata, **frames}

    def list_windows(self, model_name: str) -> list[str]:
        model_dir = self.root_dir / _safe_part(model_name)
        return sorted(path.name for path in model_dir.iterdir() if path.is_dir() and (path / "metadata.json").exists()) if model_dir.exists() else []

    @staticmethod
    def _replay_frame(raw_frame: pd.DataFrame, calibration_frame: pd.DataFrame, metadata: Mapping[str, Any], *,
                      family_weights: Mapping[str, float] | None, views: Sequence[str] | None,
                      families: Sequence[str] | None, zpen_gamma: float | None,
                      mkt_zcal: bool | None, component_weights: Mapping[str, float] | Sequence[float] | None) -> np.ndarray:
        components = metadata["components"]
        score_parts: list[tuple[float, np.ndarray]] = []
        for idx, component in enumerate(components):
            fw = dict(family_weights if family_weights is not None else component["family_weights"])
            if families is not None:
                allowed = set(families)
                fw = {fam: weight for fam, weight in fw.items() if fam in allowed}
            component_views = list(views if views is not None else component["views"])
            duals = {}
            for view in component_views:
                for fam in fw:
                    column = f"comp__{idx}__{view}__{fam}"
                    duals[(view, fam)] = raw_frame[column].to_numpy(dtype=np.float64)
            gamma = float(component["zpen_gamma"] if zpen_gamma is None else zpen_gamma)
            market_cal = bool(component.get("mkt_zcal", False) if mkt_zcal is None else mkt_zcal)
            scales = None
            if len(calibration_frame) > 0:
                scales = compute_ref_scales_from_duals(
                    calibration_frame, {
                        (view, fam): calibration_frame[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=np.float64)
                        for view in component_views for fam in fw
                    }, component_views, fw,
                    cal_rounds=metadata.get("cal_rounds", []),
                )
            score = combine_view_family_duals(raw_frame, duals, component_views, fw, scales, gamma, market_cal)
            if isinstance(component_weights, Mapping):
                weight = float(component_weights.get(component["name"], component["weight"]))
            elif component_weights is not None:
                weight = float(component_weights[idx])
            else:
                weight = float(component["weight"])
            score_parts.append((weight, score))
        return combine_spec_component_scores(score_parts)

    def replay_window_score(
        self, model_name: str, window_id: str, *, family_weights: Mapping[str, float] | None = None,
        views: Sequence[str] | None = None, families: Sequence[str] | None = None,
        zpen_gamma: float | None = None, mkt_zcal: bool | None = None,
        component_weights: Mapping[str, float] | Sequence[float] | None = None,
    ) -> np.ndarray:
        """零训练重放指定窗口；变更后从 cal tail raw 为每个子包重估标尺。"""
        data = self.load_window_raw(model_name, window_id)
        return self._replay_frame(data["valid_raw"], data["cal_tail_raw"], data["metadata"],
                                  family_weights=family_weights, views=views, families=families,
                                  zpen_gamma=zpen_gamma, mkt_zcal=mkt_zcal, component_weights=component_weights)

    def replay_model_oof(
        self, model_name: str, *, family_weights: Mapping[str, float] | None = None,
        views: Sequence[str] | None = None, families: Sequence[str] | None = None,
        zpen_gamma: float | None = None, mkt_zcal: bool | None = None,
        component_weights: Mapping[str, float] | Sequence[float] | None = None,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """重放模型全部窗口，返回候选分数与零拟合统计。"""
        outputs = []
        windows = self.list_windows(model_name)
        expected_snapshot: str | None = None
        expected_protocol: str | None = None
        for window_id in windows:
            loaded = self.load_window_raw(model_name, window_id)
            meta = loaded.get("metadata") or {}
            snap_sha = meta.get("data_snapshot_sha")
            proto_sha = meta.get("protocol_sha")
            if expected_snapshot is None:
                expected_snapshot, expected_protocol = snap_sha, proto_sha
            elif snap_sha != expected_snapshot or proto_sha != expected_protocol:
                raise ValueError(
                    f"模型 {model_name} 窗口 {window_id} 的数据/协议指纹与其他窗口不一致，拒绝混拼新旧月窗 OOF"
                )
            valid = loaded["valid_raw"].copy()
            valid["score"] = self._replay_frame(
                valid, loaded["cal_tail_raw"], loaded["metadata"], family_weights=family_weights,
                views=views, families=families, zpen_gamma=zpen_gamma,
                mkt_zcal=mkt_zcal, component_weights=component_weights,
            )
            outputs.append(valid)
        result = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=["score"])
        return result, {"fit_count": 0, "windows_replayed": len(windows)}
