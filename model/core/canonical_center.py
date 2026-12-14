"""严格因果的冻结前缀中心化转换器（Canonical Prefix Centerer）。

设计依据（专家审阅 2.2 / 2.3 节）：
1. 仅作用于非让盘（kind != 'hcap'）的正标量乘方向列，保留已有明确经济零点的残差列不动；
2. 仅在当折训练前缀的 canonical 侧（side_tag == 'over'）按唯一 (match_id, league, mcat, kind, is_half) 去重估计，
   避免一场展开 20 个合同被重复计权 20 次；
3. 按 (league, mcat, kind, is_half) 向父组 (mcat, kind, is_half) 做固定强度 K 收缩，
   并施加自适应+绝对尺度地板，防止低方差列除以极小标准差后放大噪音；
4. 变换阶段先用 sgn 还原无符号标量 a = x * sgn，标准化后再乘回 sgn，严格保持正反双边和为 0。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

# 预注册的非让盘正标量乘方向列（剔除了全部已有真实经济零点的残差/边际特征）
CANONICAL_CENTER_COLS: tuple[str, ...] = (
    # 跨市场 / 1x2 标量
    "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
    "xm_hcap_cor_dir", "xm_cor_to_goal", "xm_half_cor_ratio",
    # 裁判标量与硬编码 4.0 牌盘交互
    "ref_cards_bayes", "ref_cards_r5", "ref_fouls_bayes",
    "card_ref_inter", "card_clash_edge",
    # 进攻基本面正标量
    "xg_edge_all",
    # 赛程负荷 / 阵容延续 / FIFA 正标量
    "rest_days_dir", "games_7d_dir", "games_14d_dir",
    "continuity_w_dir", "new_coach_w5_dir",
    "fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir",
    # 临场首发 10 维正标量
    "live_xi_overlap_dir", "live_unexpected_out_dir", "live_unexpected_in_dir",
    "live_gk_chg_dir", "live_form_chg_dir", "live_form_att_dir", "live_form_def_dir",
    "live_xi_foul_dir", "live_xi_cards_dir", "live_xi_mins_share_dir",
)

_GRP_KEYS = ("league", "mcat", "kind", "is_half")
_PAR_KEYS = ("mcat", "kind", "is_half")


@dataclass
class CanonicalPrefixCenterer:
    """在训练前缀上拟合分组均值/标准差并冻结，供训练折与验证折无泄露共用。"""

    cols: Sequence[str] = CANONICAL_CENTER_COLS
    shrink_k: float = 50.0
    abs_scale_floor: float = 1e-3
    rel_scale_floor: float = 0.25
    active_cols_: list[str] = field(default_factory=list, init=False)
    group_stats_: dict[str, dict[tuple, tuple[float, float]]] = field(default_factory=dict, init=False)
    parent_stats_: dict[str, dict[tuple, tuple[float, float]]] = field(default_factory=dict, init=False)
    global_stats_: dict[str, tuple[float, float]] = field(default_factory=dict, init=False)

    def fit(self, tr_df: pd.DataFrame) -> "CanonicalPrefixCenterer":
        """仅基于训练前缀非让盘 canonical 侧（over）唯一比赛上下文估计收缩中心与尺度。"""
        self.active_cols_ = [c for c in self.cols if c in tr_df.columns]
        self.group_stats_ = {}
        self.parent_stats_ = {}
        self.global_stats_ = {}
        if not self.active_cols_ or tr_df.empty:
            return self

        nh_over = tr_df.loc[
            tr_df["kind"].astype(str).ne("hcap")
            & tr_df["side_tag"].astype(str).eq("over")
        ].copy()
        if nh_over.empty:
            return self

        # 关键约束：同一物理比赛在同语义组内无论展开多少盘口合同，仅计权 1 次。
        nh_over["is_half"] = pd.to_numeric(nh_over["is_half"], errors="coerce").fillna(0).astype(int)
        for c in self.active_cols_:
            nh_over[c] = pd.to_numeric(nh_over[c], errors="coerce").astype(float)
        dedup_keys = ["match_id", *_GRP_KEYS]
        uniq = nh_over.groupby(dedup_keys, sort=False, as_index=False)[self.active_cols_].mean()

        k = float(self.shrink_k)
        for col in self.active_cols_:
            vals = uniq[col].dropna().to_numpy(dtype=float)
            if len(vals) == 0:
                self.global_stats_[col] = (0.0, 1.0)
                self.parent_stats_[col] = {}
                self.group_stats_[col] = {}
                continue
            g_mu = float(np.mean(vals))
            g_sd_raw = float(np.std(vals))
            s_floor = max(float(self.abs_scale_floor), float(self.rel_scale_floor) * g_sd_raw)
            g_sd = max(g_sd_raw, s_floor)
            self.global_stats_[col] = (g_mu, g_sd)

            # 父组 (mcat, kind, is_half) 统计并向全局做温和收缩
            par_map: dict[tuple, tuple[float, float]] = {}
            sub_valid = uniq.loc[uniq[col].notna(), [*_GRP_KEYS, col]]
            for pkey, pgrp in sub_valid.groupby(list(_PAR_KEYS), sort=False):
                pv = pgrp[col].to_numpy(dtype=float)
                pn = float(len(pv))
                pmu = (pn * float(np.mean(pv)) + 10.0 * g_mu) / (pn + 10.0)
                pvar = (pn * float(np.var(pv)) + 10.0 * (g_sd ** 2)) / (pn + 10.0)
                par_map[pkey] = (pmu, max(float(np.sqrt(max(pvar, 0.0))), s_floor))
            self.parent_stats_[col] = par_map

            # 细分组 (league, mcat, kind, is_half) 向父组做固定强度 K 收缩
            grp_map: dict[tuple, tuple[float, float]] = {}
            for gkey, ggrp in sub_valid.groupby(list(_GRP_KEYS), sort=False):
                gv = ggrp[col].to_numpy(dtype=float)
                gn = float(len(gv))
                pkey = gkey[1:]
                pmu, psd = par_map.get(pkey, (g_mu, g_sd))
                mu_shrunk = (gn * float(np.mean(gv)) + k * pmu) / (gn + k)
                var_shrunk = (gn * float(np.var(gv)) + k * (psd ** 2)) / (gn + k)
                grp_map[gkey] = (mu_shrunk, max(float(np.sqrt(max(var_shrunk, 0.0))), s_floor))
            self.group_stats_[col] = grp_map
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """使用冻结参数变换数据集，保留 hcap 行不动并严格保持非让盘正反双边反对称。"""
        out = df.copy()
        if not self.active_cols_ or out.empty:
            return out

        nh_mask = out["kind"].astype(str).ne("hcap").to_numpy()
        if not nh_mask.any():
            return out

        idx_nh = np.flatnonzero(nh_mask)
        sides = out["side_tag"].astype(str).to_numpy()[idx_nh]
        sgn = np.where(sides == "over", 1.0, np.where(sides == "under", -1.0, 0.0))
        valid_sgn = sgn != 0.0
        if not valid_sgn.any():
            return out

        idx_use = idx_nh[valid_sgn]
        sgn_use = sgn[valid_sgn]
        lg_arr = out["league"].astype(str).to_numpy()[idx_use]
        mc_arr = out["mcat"].astype(str).to_numpy()[idx_use]
        kd_arr = out["kind"].astype(str).to_numpy()[idx_use]
        hf_arr = pd.to_numeric(out["is_half"], errors="coerce").fillna(0).astype(int).to_numpy()[idx_use]
        # 向量化：仅对唯一的 (league, mcat, kind, is_half) 组合查表 1 次（~60 组），再按整数码 O(N) 索引全部 31 列。
        gkey_df = pd.DataFrame({"lg": lg_arr, "mc": mc_arr, "kd": kd_arr, "hf": hf_arr})
        codes, uniques = pd.factorize(pd.MultiIndex.from_frame(gkey_df), sort=False)
        uniq_list = list(uniques)
        n_uniq = len(uniq_list)

        for col in self.active_cols_:
            if col not in out.columns:
                continue
            g_mu, g_sd = self.global_stats_[col]
            par_map = self.parent_stats_[col]
            grp_map = self.group_stats_[col]
            u_mu = np.empty(n_uniq, dtype=float)
            u_sd = np.empty(n_uniq, dtype=float)
            for ui, gk in enumerate(uniq_list):
                stat = grp_map.get(gk) or par_map.get(gk[1:])
                if stat is not None:
                    u_mu[ui], u_sd[ui] = stat
                else:
                    u_mu[ui], u_sd[ui] = g_mu, g_sd
            mu_vec = u_mu[codes]
            sd_vec = u_sd[codes]

            col_vals = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=float, copy=True)
            raw_x = col_vals[idx_use]
            # 先还原无符号标量 a = x * sgn，减冻结中心除以冻结尺度后再乘回 sgn。
            a_unsigned = raw_x * sgn_use
            transformed = sgn_use * ((a_unsigned - mu_vec) / sd_vec)
            # 缺失值参与推理时必须回到严格中性点；旧 joblib 实例会复用此方法，
            # 因此该修复无需重训或改动冻结模型包。真实有限值（包括 0）保持原变换。
            col_vals[idx_use] = np.where(np.isfinite(raw_x), transformed, 0.0)
            # hcap 行不做中心化，但同一输入列的真缺失也不能以 NaN 进入下游模型。
            col_vals[~np.isfinite(col_vals)] = 0.0
            out[col] = col_vals
        return out
