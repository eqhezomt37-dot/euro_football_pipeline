"""只读、O(M+N) 时间轴增量生成 V3.3 F1/F2/F5/F6 研究旁路特征。"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from model.features.match_spine import history_digest, open_readonly_db
from model.pipelines.paths import DATASETS_DIR, PROJECT_ROOT
from core.common import normalize_fixture_id
from core.team_lookup import translate_name

# Football-Data 缩写队名与标准中文名的显式兜底映射，避免未开赛场次按中文队名查英文历史表归零。
_FD_TEAM_ALIASES = {
    "Ein Frankfurt": "法兰克福",
    "Leverkusen": "勒沃库森",
    "M'gladbach": "门兴格拉德巴赫",
    "Dortmund": "多特蒙德",
}


def _canon_team(name, league=None) -> str:
    """将 FD 英文队名与线上中文队名统一归一到标准中文名（未知队名原样保留以兼容合成单测）。"""
    text = str(name or "").strip()
    if not text:
        return ""
    if text in _FD_TEAM_ALIASES:
        return _FD_TEAM_ALIASES[text]
    lg = str(league or "").strip() or None
    return str(translate_name(text, league=lg) or text).strip()

DB_PATH = PROJECT_ROOT / "data/europe_football.sqlite3"
OUT_PATH = PROJECT_ROOT / "research/experiments/EXP-V33-FAST-LAB/v33_micro_sidecar.parquet"
SIDE_KEYS = ["match_id", "track", "decision_as_of_utc", "market_key", "target_team", "is_half", "side_tag", "line", "snapshot_id"]
FD_COLS = ["match_id", "league", "kickoff_utc", "referee", "home_team", "away_team", "hf", "af", "hy", "ay", "hr", "ar", "hs", "as_", "hc", "ac"]
FIX_COLS = ["fixture_id", "kickoff_utc", "home_team", "away_team", "home_corners", "away_corners", "home_reds", "away_reds", "home_goals", "away_goals"]
EVENT_NAMES = {"goal", "corner", "red_card", "second_yellow", "yellow_red", "yellowred"}


def _as_time(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, format="mixed", utc=True, errors="coerce").astype("datetime64[ns, UTC]")


_norm_match_id = normalize_fixture_id


def _side_sign_arr(sides: pd.Series) -> np.ndarray:
    s = sides.astype(str).str.lower().to_numpy()
    out = np.zeros(len(s), dtype=np.float64)
    out[np.isin(s, ["over", "home", "主", "主队", "+1", "1"])] = 1.0
    out[np.isin(s, ["under", "away", "客", "客队", "-1"])] = -1.0
    return out


def _project_vec(
    dh: np.ndarray, da: np.ndarray, mcat: np.ndarray, kind: np.ndarray,
    target_team: np.ndarray, is_half: np.ndarray, sign: np.ndarray, active_mcat: str,
) -> np.ndarray:
    """向量化投影 (dh, da) 到各合同方向；半场无对应物理支持时回 0。"""
    active = (mcat == active_mcat) & (~is_half)
    val = np.where(
        kind == "team_total",
        np.where(target_team == "home", dh, da),
        np.where(kind == "hcap", dh - da, dh + da),
    )
    return np.where(active, sign * val, 0.0)


def _event_minute(event: dict) -> float | None:
    value = event.get("minute")
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip()
    try:
        if "+" in raw:
            base, added = raw.split("+", 1)
            return float(base) + float(added)
        return float(raw)
    except ValueError:
        return None


def _fixture_state_summary(fixture: pd.Series, events_json: str) -> dict | None:
    """核验终值后汇总 11v11 比分状态角球；首红准确截断暴露。"""
    try:
        events = json.loads(events_json)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(events, list):
        return None
    normalized = []
    for event in events:
        if not isinstance(event, dict) or event.get("type") not in EVENT_NAMES:
            continue
        minute = _event_minute(event)
        team = event.get("team")
        if minute is None or team not in {"home", "away"}:
            continue
        raw_minute = str(event.get("minute", ""))
        if minute > 90 and "+" not in raw_minute:
            return None
        normalized.append((minute, event["type"], team))
    if not all(pd.notna(fixture[c]) for c in ("home_goals", "away_goals", "home_reds", "away_reds", "home_corners", "away_corners")):
        return None
    goal_events = sum(t == "goal" for _, t, _ in normalized)
    red_events = sum(t in {"red_card", "second_yellow", "yellow_red", "yellowred"} for _, t, _ in normalized)
    corner_events = sum(t == "corner" for _, t, _ in normalized)
    if (goal_events != int(fixture["home_goals"] + fixture["away_goals"])
            or red_events != int(fixture["home_reds"] + fixture["away_reds"])
            or abs(corner_events - int(fixture["home_corners"] + fixture["away_corners"])) > 1):
        return None
    normalized.sort(key=lambda e: e[0])
    by_minute: dict[float, set[str]] = {}
    for minute, event_type, _ in normalized:
        by_minute.setdefault(minute, set()).add(event_type)
    same_minute_approx = any({"goal", "corner"}.issubset(kinds) for kinds in by_minute.values())
    first_red = min((m for m, t, _ in normalized if t in {"red_card", "second_yellow", "yellow_red", "yellowred"}), default=90.0)
    regular_end = max([90.0] + [m for m, _, _ in normalized if m > 90])
    end = min(regular_end, first_red)
    if end <= 0.0:
        return None
    score_h = score_a = 0
    last = 0.0
    exp_h, exp_a = np.zeros(3), np.zeros(3)
    cor_h, cor_a = np.zeros(3), np.zeros(3)
    allow_h, allow_a = np.zeros(3), np.zeros(3)
    for minute, typ, team in normalized:
        if minute > end:
            break
        sh = 0 if score_h > score_a else (1 if score_h == score_a else 2)
        sa = 2 - sh
        dt = max(0.0, minute - last)
        exp_h[sh] += dt
        exp_a[sa] += dt
        if typ == "corner":
            if team == "home":
                cor_h[sh] += 1.0
                allow_a[sa] += 1.0
            else:
                cor_a[sa] += 1.0
                allow_h[sh] += 1.0
        elif typ == "goal":
            if team == "home":
                score_h += 1
            else:
                score_a += 1
        last = minute
    sh = 0 if score_h > score_a else (1 if score_h == score_a else 2)
    dt = max(0.0, end - last)
    exp_h[sh] += dt
    exp_a[2 - sh] += dt
    return {
        "exp_h": exp_h, "exp_a": exp_a, "cor_h": cor_h, "cor_a": cor_a,
        "allow_h": allow_h, "allow_a": allow_a, "same_minute_approx": same_minute_approx, "valid": True,
    }


def compute_micro_features(
    decisions: pd.DataFrame,
    fd_matches: pd.DataFrame,
    fixtures: pd.DataFrame | None = None,
    fixture_events: pd.DataFrame | None = None,
    web_odds: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """O(M + N) 时间轴单遍增量推进计算 F1/F2/F5/F6 旁路列，杜绝逐行回扫历史。"""
    missing = [c for c in SIDE_KEYS if c not in decisions]
    if missing:
        raise ValueError(f"决策表缺少旁路完整合同键: {missing}")
    target = decisions.copy().reset_index(drop=True)
    if target.duplicated(SIDE_KEYS).any():
        raise ValueError("决策旁路完整键不唯一")

    target["_decision"] = _as_time(target["decision_as_of_utc"])
    if target["_decision"].isna().any():
        raise ValueError("决策时点缺失或无效")

    # 关联 FD 元信息（优先通过 web_odds_5d 映射，否则退回 match_id）
    fd = fd_matches.copy()
    fd["_ready"] = _as_time(fd["kickoff_utc"]) + pd.Timedelta(minutes=150)
    fd["fd_match_id"] = fd["match_id"].astype(str)
    for col in ("hf", "af", "hy", "ay", "hr", "ar", "hs", "as_", "hc", "ac"):
        if col in fd:
            fd[col] = pd.to_numeric(fd[col], errors="coerce")
        else:
            fd[col] = np.nan
    fd["referee"] = fd["referee"].fillna("").astype(str).str.strip() if "referee" in fd else ""

    if web_odds is not None and not web_odds.empty:
        links = web_odds[["fixture_id", "fd_match_id"]].dropna(subset=["fd_match_id"]).drop_duplicates("fixture_id").copy()
        links["_fid_str"] = links["fixture_id"].map(_norm_match_id)
        links["fd_match_id"] = links["fd_match_id"].astype(str)
        target["_mid_str"] = target["match_id"].map(_norm_match_id)
        target = target.merge(links[["_fid_str", "fd_match_id"]], left_on="_mid_str", right_on="_fid_str", how="left")
        target["fd_match_id"] = target["fd_match_id"].fillna(target["_mid_str"]).astype(str)
    elif "fd_match_id" not in target:
        target["fd_match_id"] = target["match_id"].astype(str)
    else:
        target["fd_match_id"] = target["fd_match_id"].fillna(target["match_id"].astype(str)).astype(str)

    # FD 历史聚合与线上待推场次统一将队名归一为标准中文名，消除英文 FD 与中文赛程跨源错配。
    for col in ("home_team", "away_team"):
        if col in fd:
            fd[col] = [
                _canon_team(team, lg)
                for team, lg in zip(fd[col].tolist(), fd["league"].tolist() if "league" in fd else [None] * len(fd))
            ]

    fd_meta = fd[["fd_match_id", "league", "home_team", "away_team", "referee"]].drop_duplicates("fd_match_id")
    target = target.merge(fd_meta, on="fd_match_id", how="left", suffixes=("", "_fd"))
    # FD 历史聚合统一优先使用 FD 自身队名/联赛/裁判，避免跨源拼写差异
    for col in ("league", "home_team", "away_team", "referee"):
        fd_c = f"{col}_fd"
        if fd_c in target.columns:
            base_s = target[col] if col in target.columns else pd.Series(np.nan, index=target.index)
            target[f"_fd_{col}"] = target[fd_c].where(target[fd_c].notna() & target[fd_c].astype(str).ne(""), base_s)
        elif col in target.columns:
            target[f"_fd_{col}"] = target[col]
        else:
            target[f"_fd_{col}"] = np.nan
    for col in ("_fd_home_team", "_fd_away_team"):
        target[col] = [
            _canon_team(team, lg) if pd.notna(team) else np.nan
            for team, lg in zip(target[col].tolist(), target["_fd_league"].tolist())
        ]

    # 提取唯一目标比赛 (match_id, decision_ns) 按时间排序，单遍推进 O(M)
    target["_dec_ns"] = target["_decision"].astype("int64")
    uniq_m = (
        target.drop_duplicates(["match_id", "_dec_ns"])
        .sort_values("_dec_ns", kind="mergesort")
        .reset_index(drop=True)
    )

    # === 1. 单遍时间轴推进 F1 / F2 / F5（基于 fd_matches，按联赛分组累计）===
    fd_valid = fd.loc[fd["_ready"].notna()].copy()
    fd_valid["_ready_ns"] = fd_valid["_ready"].astype("int64")
    fd_valid = fd_valid.sort_values("_ready_ns", kind="mergesort").reset_index(drop=True)

    # 联赛累计器：F1(全部完整hf/af/hy/ay)、F2(无红牌)、F5(无红牌完整射门角球)
    lg_f1 = defaultdict(lambda: [0.0, 0.0, 0.0])  # [sum_y, sum_f, n_matches]
    ref_f1 = defaultdict(lambda: [0.0, 0.0, 0])   # (lg, ref) -> [sum_y, sum_f, n]
    tm_f1 = defaultdict(lambda: [0.0, 0.0, 0])    # (lg, team) -> [sum_com, sum_draw, n]

    lg_f2 = defaultdict(lambda: [0.0, 0.0, 0])    # [sum_y, sum_f, n_matches]
    tm_f2 = defaultdict(lambda: [0.0, 0.0, 0])    # (lg, team) -> [sum_com, sum_draw, n]

    lg_f5 = defaultdict(lambda: [0.0, 0.0, 0])    # [sum_c, sum_s, n_matches]
    tm_f5 = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0])  # [s_for, s_allow, c_for, c_allow, n]

    f1_res: dict[tuple[str, int], tuple[float, float, bool, int]] = {}
    f2_res: dict[tuple[str, int], tuple[float, float, bool, int]] = {}
    f5_res: dict[tuple[str, int], tuple[float, float, bool, int]] = {}

    fd_rows = list(fd_valid[["_ready_ns", "league", "referee", "home_team", "away_team",
                             "hf", "af", "hy", "ay", "hr", "ar", "hs", "as_", "hc", "ac"]].itertuples(index=False, name=None))
    p = 0
    n_fd = len(fd_rows)
    cad_col = "corner_ad_expectation" if "corner_ad_expectation" in uniq_m.columns else None
    if cad_col is None:
        uniq_m["_cad"] = np.nan
    else:
        uniq_m["_cad"] = pd.to_numeric(uniq_m[cad_col], errors="coerce")
    for row in uniq_m[["match_id", "_dec_ns", "_fd_league", "_fd_referee", "_fd_home_team", "_fd_away_team", "_cad"]].itertuples(index=False, name=None):
        mid, dec_ns, lg, ref, ht, at, row_cad = row
        while p < n_fd and fd_rows[p][0] <= dec_ns:
            _, rlg, rref, rht, rat, hf, af, hy, ay, hr, ar, hs, as_, hc, ac = fd_rows[p]
            p += 1
            if not (np.isfinite(hf) and np.isfinite(af) and np.isfinite(hy) and np.isfinite(ay)):
                continue
            lf = lg_f1[rlg]
            lf[0] += hy + ay; lf[1] += hf + af; lf[2] += 1.0
            if rref:
                rr = ref_f1[(rlg, rref)]
                rr[0] += hy + ay; rr[1] += hf + af; rr[2] += 1
            th = tm_f1[(rlg, rht)]; th[0] += hf; th[1] += af; th[2] += 1
            ta = tm_f1[(rlg, rat)]; ta[0] += af; ta[1] += hf; ta[2] += 1

            no_red = np.isfinite(hr) and np.isfinite(ar) and hr == 0.0 and ar == 0.0
            if no_red:
                l2 = lg_f2[rlg]
                l2[0] += hy + ay; l2[1] += hf + af; l2[2] += 1
                th2 = tm_f2[(rlg, rht)]; th2[0] += hf; th2[1] += af; th2[2] += 1
                ta2 = tm_f2[(rlg, rat)]; ta2[0] += af; ta2[1] += hf; ta2[2] += 1
                if np.isfinite(hs) and np.isfinite(as_) and np.isfinite(hc) and np.isfinite(ac):
                    l5 = lg_f5[rlg]
                    l5[0] += hc + ac; l5[1] += hs + as_; l5[2] += 1
                    th5 = tm_f5[(rlg, rht)]; th5[0] += hs; th5[1] += as_; th5[2] += hc; th5[3] += ac; th5[4] += 1
                    ta5 = tm_f5[(rlg, rat)]; ta5[0] += as_; ta5[1] += hs; ta5[2] += ac; ta5[3] += hc; ta5[4] += 1

        if pd.isna(lg) or pd.isna(ht) or pd.isna(at):
            continue
        mkey = (_norm_match_id(mid), int(dec_ns))
        # 计算 F1
        lf = lg_f1.get(lg)
        if lf and lf[1] > 0 and lf[2] > 0:
            lg_rate = lf[0] / lf[1]
            rr = ref_f1.get((lg, str(ref or "").strip()))
            th = tm_f1.get((lg, ht))
            ta = tm_f1.get((lg, at))
            if rr and rr[2] >= 15 and th and ta and th[2] > 0 and ta[2] > 0:
                tau_f = 15.0 * (lf[1] / lf[2])
                theta = (rr[0] + tau_f * lg_rate) / (rr[1] + tau_f)
                fhat_h = 0.5 * (th[0] / th[2] + ta[1] / ta[2])
                fhat_a = 0.5 * (ta[0] / ta[2] + th[1] / th[2])
                f1_res[mkey] = (fhat_h * (theta - lg_rate), fhat_a * (theta - lg_rate), True, int(rr[2]))

        # 计算 F2
        l2 = lg_f2.get(lg)
        if l2 and l2[2] >= 5 and l2[1] > 0:
            mu_f2 = l2[1] / (2.0 * l2[2])
            lg_rate2 = l2[0] / l2[1]
            th2 = tm_f2.get((lg, ht))
            ta2 = tm_f2.get((lg, at))
            if th2 and ta2 and th2[2] >= 5 and ta2[2] >= 5 and mu_f2 > 0:
                hf_c = (th2[0] + 5.0 * mu_f2) / (th2[2] + 5.0)
                hd_c = (th2[1] + 5.0 * mu_f2) / (th2[2] + 5.0)
                af_c = (ta2[0] + 5.0 * mu_f2) / (ta2[2] + 5.0)
                ad_c = (ta2[1] + 5.0 * mu_f2) / (ta2[2] + 5.0)
                dh2 = lg_rate2 * ((hf_c * ad_c) / mu_f2 - 0.5 * (hf_c + ad_c))
                da2 = lg_rate2 * ((af_c * hd_c) / mu_f2 - 0.5 * (af_c + hd_c))
                f2_res[mkey] = (dh2, da2, True, int(l2[2]))

        # 计算 F5
        l5 = lg_f5.get(lg)
        if l5 and l5[2] >= 5 and l5[1] > 0:
            lg_k = l5[0] / l5[1]
            tau_s = 5.0 * (l5[1] / (2.0 * l5[2]))
            th5 = tm_f5.get((lg, ht))
            ta5 = tm_f5.get((lg, at))
            if th5 and ta5 and th5[4] >= 5 and ta5[4] >= 5:
                s_h, sa_h = th5[0] / th5[4], th5[1] / th5[4]
                s_a, sa_a = ta5[0] / ta5[4], ta5[1] / ta5[4]
                k_h = (th5[2] + tau_s * lg_k) / (th5[0] + tau_s)
                ka_h = (th5[3] + tau_s * lg_k) / (th5[1] + tau_s)
                k_a = (ta5[2] + tau_s * lg_k) / (ta5[0] + tau_s)
                ka_a = (ta5[3] + tau_s * lg_k) / (ta5[1] + tau_s)
                base_h = float(row_cad) if row_cad is not None and np.isfinite(row_cad) else 0.5 * (th5[2] / th5[4] + ta5[3] / ta5[4])
                base_a = float(row_cad) if row_cad is not None and np.isfinite(row_cad) else 0.5 * (ta5[2] / ta5[4] + th5[3] / th5[4])
                dh5 = 0.5 * (s_h + sa_a) * 0.5 * (k_h + ka_a) - base_h
                da5 = 0.5 * (s_a + sa_h) * 0.5 * (k_a + ka_h) - base_a
                f5_res[mkey] = (dh5, da5, True, int(2 * l5[2]))

    # === 2. 单遍时间轴推进 F6（基于 fixtures + fixture_events，先解析一次全部有效比赛）===
    f6_res: dict[tuple[str, int], tuple[float, float, bool, int, bool]] = {}
    if fixtures is not None and fixture_events is not None and not fixtures.empty:
        evmap = dict(zip(fixture_events["fixture_id"].map(_norm_match_id), fixture_events["events_json"]))
        fx = fixtures.copy()
        fx["_fid_str"] = fx["fixture_id"].map(_norm_match_id)
        # 仅保留相关目标或有事件流的比赛
        fx = fx.loc[fx["_fid_str"].isin(evmap)].copy()
        fx["_ready_ns"] = (_as_time(fx["kickoff_utc"]) + pd.Timedelta(minutes=150)).astype("int64")
        fx = fx.sort_values("_ready_ns", kind="mergesort").reset_index(drop=True)

        # 建立 fixture_id -> (home_team, away_team) 映射，保证 F6 队名与 fixtures 内部 100% 一致
        fx_teams = dict(zip(fx["_fid_str"], zip(fx["home_team"], fx["away_team"])))
        parsed_fx: list[tuple[int, str, str, dict]] = []
        for row_t in fx[
            ["_fid_str", "_ready_ns", "home_team", "away_team", "home_goals", "away_goals",
             "home_reds", "away_reds", "home_corners", "away_corners"]
        ].itertuples(index=False, name=None):
            fid_s, ready_ns, h_team, a_team, hg, ag, hr, ar, hc, ac = row_t
            ej = evmap.get(fid_s)
            if not ej:
                continue
            row_dict = {
                "home_goals": hg, "away_goals": ag, "home_reds": hr,
                "away_reds": ar, "home_corners": hc, "away_corners": ac,
            }
            summ = _fixture_state_summary(row_dict, ej)
            if summ:
                parsed_fx.append((int(ready_ns), str(h_team), str(a_team), summ))

        tm_exp = defaultdict(lambda: np.zeros(3))
        tm_cor = defaultdict(lambda: np.zeros(3))
        tm_all = defaultdict(lambda: np.zeros(3))
        lg_exp = np.zeros(3)
        lg_cor = np.zeros(3)
        any_approx = False

        q = 0
        n_pf = len(parsed_fx)
        for mid, dec_ns, ht_fb, at_fb in uniq_m[["match_id", "_dec_ns", "_fd_home_team", "_fd_away_team"]].itertuples(index=False, name=None):
            while q < n_pf and parsed_fx[q][0] <= dec_ns:
                _, h_t, a_t, sm = parsed_fx[q]
                q += 1
                lg_exp += sm["exp_h"] + sm["exp_a"]
                lg_cor += sm["cor_h"] + sm["cor_a"]
                tm_exp[h_t] += sm["exp_h"]; tm_cor[h_t] += sm["cor_h"]; tm_all[h_t] += sm["allow_h"]
                tm_exp[a_t] += sm["exp_a"]; tm_cor[a_t] += sm["cor_a"]; tm_all[a_t] += sm["allow_a"]
                if sm["same_minute_approx"]:
                    any_approx = True

            mstr = _norm_match_id(mid)
            if mstr in fx_teams:
                ht, at = str(fx_teams[mstr][0]), str(fx_teams[mstr][1])
            elif pd.notna(ht_fb) and pd.notna(at_fb):
                ht, at = str(ht_fb), str(at_fb)
            else:
                continue
            eh, ea = tm_exp.get(ht), tm_exp.get(at)
            if eh is None or ea is None or eh.sum() <= 0.0 or ea.sum() <= 0.0:
                continue
            mu_s = np.divide(lg_cor, lg_exp / 90.0, out=np.full(3, 1.0), where=lg_exp > 0)
            mu_s = np.maximum(mu_s, 1e-6)
            ch, ah = tm_cor[ht], tm_all[ht]
            ca, aa = tm_cor[at], tm_all[at]
            dh6 = da6 = 0.0
            for st in range(3):
                opp_st = 2 - st
                att_h = (ch[st] + 3.0 * mu_s[st]) / ((eh[st] + 270.0) / 90.0)
                opp_allow_a = (aa[opp_st] + 3.0 * mu_s[opp_st]) / ((ea[opp_st] + 270.0) / 90.0)
                dh6 += (eh[st] / eh.sum()) * (att_h * opp_allow_a / mu_s[st] - att_h)

                att_a = (ca[st] + 3.0 * mu_s[st]) / ((ea[st] + 270.0) / 90.0)
                opp_allow_h = (ah[opp_st] + 3.0 * mu_s[opp_st]) / ((eh[opp_st] + 270.0) / 90.0)
                da6 += (ea[st] / ea.sum()) * (att_a * opp_allow_h / mu_s[st] - att_a)
            f6_res[(mstr, int(dec_ns))] = (dh6, da6, True, int(eh.sum() + ea.sum()), any_approx)

    # === 3. 向量化映射回全部 N 行合同 ===
    n = len(target)
    mkeys = list(zip(target["match_id"].map(_norm_match_id).tolist(), target["_dec_ns"].astype(np.int64).tolist()))
    mcat_arr = target["mcat"].astype(str).to_numpy() if "mcat" in target else np.full(n, "", dtype=object)
    kind_arr = target["kind"].astype(str).to_numpy() if "kind" in target else np.full(n, "total", dtype=object)
    tt_arr = target["target_team"].astype(str).to_numpy() if "target_team" in target else np.full(n, "", dtype=object)
    half_arr = target["is_half"].astype(bool).to_numpy() if "is_half" in target else np.zeros(n, dtype=bool)
    sign_arr = _side_sign_arr(target["side_tag"])

    out = target[SIDE_KEYS].copy()
    for fname, res_map, active_mcat in (
        ("ref_card_per_foul_edge", f1_res, "card"),
        ("foul_supply_demand_edge", f2_res, "card"),
        ("shot_corner_conv_edge", f5_res, "corner"),
        ("opp_state_corner_edge", f6_res, "corner"),
    ):
        dh = np.zeros(n, dtype=np.float64)
        da = np.zeros(n, dtype=np.float64)
        val = np.zeros(n, dtype=bool)
        cov = np.zeros(n, dtype=np.int64)
        approx = np.zeros(n, dtype=bool)
        for i, mk in enumerate(mkeys):
            rec = res_map.get(mk)
            if rec is not None:
                dh[i], da[i], val[i], cov[i] = rec[0], rec[1], rec[2], rec[3]
                if len(rec) >= 5:
                    approx[i] = rec[4]
        active = (mcat_arr == active_mcat) & (~half_arr)
        out[fname] = _project_vec(dh, da, mcat_arr, kind_arr, tt_arr, half_arr, sign_arr, active_mcat)
        out[f"{fname}_valid"] = val & active
        out[f"{fname}_coverage"] = np.where(active, cov, 0)
        if fname == "opp_state_corner_edge":
            out["opp_state_corner_edge_approx"] = approx & val & active
    return out


def build_micro_features(
    decisions: pd.DataFrame, db_path: Path = DB_PATH, out_path: Path | None = OUT_PATH,
) -> pd.DataFrame:
    """只读连接主库，生成并可选写出旁路 Parquet。"""
    with open_readonly_db(db_path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"fd_matches", "fixtures", "fixture_events", "web_odds_5d"}.issubset(tables):
            raise ValueError("主库缺少 F1/F2/F5/F6 所需表")
        fd = pd.read_sql_query(f"SELECT {','.join(FD_COLS)} FROM fd_matches", conn)
        fixtures = pd.read_sql_query(f"SELECT {','.join(FIX_COLS)} FROM fixtures", conn)
        events = pd.read_sql_query("SELECT fixture_id, events_json FROM fixture_events", conn)
        odds = pd.read_sql_query("SELECT fixture_id, fd_match_id FROM web_odds_5d", conn)
    result = compute_micro_features(decisions, fd, fixtures, events, odds)
    if out_path is not None:
        output = Path(out_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(output, index=False)
    return result


_F2_COLS = ["match_id", "league", "kickoff_utc", "home_team", "away_team", "hf", "af", "hy", "ay", "hr", "ar"]
# v2：统一慢路径与快缓存的红牌缺失过滤口径，强制淘汰旧 schema_ver=1 磁盘缓存。
F2_CACHE_SCHEMA_VER = 2
_F2_STATE_CACHE = PROJECT_ROOT / "data" / "runtime" / "cache" / "v33_f2_state.joblib"


def eligible_fd_f2_rows(fd: pd.DataFrame) -> pd.Series:
    """慢路径与冷/热缓存共用的 F2 11v11 合格行判定：六项均有限且主客红牌明确为 0。"""
    if fd.empty:
        return pd.Series(dtype=bool, index=fd.index)
    hf = pd.to_numeric(fd["hf"], errors="coerce").to_numpy(dtype=float)
    af = pd.to_numeric(fd["af"], errors="coerce").to_numpy(dtype=float)
    hy = pd.to_numeric(fd["hy"], errors="coerce").to_numpy(dtype=float)
    ay = pd.to_numeric(fd["ay"], errors="coerce").to_numpy(dtype=float)
    hr = pd.to_numeric(fd["hr"], errors="coerce").to_numpy(dtype=float)
    ar = pd.to_numeric(fd["ar"], errors="coerce").to_numpy(dtype=float)
    ok = (
        np.isfinite(hf) & np.isfinite(af) & np.isfinite(hy) & np.isfinite(ay)
        & np.isfinite(hr) & np.isfinite(ar)
        & (hr == 0.0) & (ar == 0.0)
    )
    return pd.Series(ok, index=fd.index)


def _compute_f2_from_state(decisions: pd.DataFrame, lg_f2: dict, tm_f2: dict) -> pd.DataFrame:
    """利用已累计完结的 (lg_f2, tm_f2) 字典在毫秒内投影小批次临场选单的 F2。"""
    target = decisions.copy().reset_index(drop=True)
    n = len(target)
    dh = np.zeros(n, dtype=np.float64)
    da = np.zeros(n, dtype=np.float64)
    val = np.zeros(n, dtype=bool)
    lgs = target["league"].tolist() if "league" in target else [None] * n
    hts = target["home_team"].tolist() if "home_team" in target else [None] * n
    ats = target["away_team"].tolist() if "away_team" in target else [None] * n
    for i, (lg, ht_raw, at_raw) in enumerate(zip(lgs, hts, ats)):
        l2 = lg_f2.get(lg)
        if not l2 or l2[2] < 5 or l2[1] <= 0:
            continue
        mu_f2 = l2[1] / (2.0 * l2[2])
        lg_rate2 = l2[0] / l2[1]
        ht = _canon_team(ht_raw, lg) if pd.notna(ht_raw) else ""
        at = _canon_team(at_raw, lg) if pd.notna(at_raw) else ""
        th2 = tm_f2.get((lg, ht))
        ta2 = tm_f2.get((lg, at))
        if th2 and ta2 and th2[2] >= 5 and ta2[2] >= 5 and mu_f2 > 0:
            hf_c = (th2[0] + 5.0 * mu_f2) / (th2[2] + 5.0)
            hd_c = (th2[1] + 5.0 * mu_f2) / (th2[2] + 5.0)
            af_c = (ta2[0] + 5.0 * mu_f2) / (ta2[2] + 5.0)
            ad_c = (ta2[1] + 5.0 * mu_f2) / (ta2[2] + 5.0)
            dh[i] = lg_rate2 * ((hf_c * ad_c) / mu_f2 - 0.5 * (hf_c + ad_c))
            da[i] = lg_rate2 * ((af_c * hd_c) / mu_f2 - 0.5 * (af_c + hd_c))
            val[i] = True
    mcat_arr = target["mcat"].astype(str).to_numpy() if "mcat" in target else np.full(n, "", dtype=object)
    kind_arr = target["kind"].astype(str).to_numpy() if "kind" in target else np.full(n, "total", dtype=object)
    tt_arr = target["target_team"].astype(str).to_numpy() if "target_team" in target else np.full(n, "", dtype=object)
    half_arr = target["is_half"].astype(bool).to_numpy() if "is_half" in target else np.zeros(n, dtype=bool)
    sign_arr = _side_sign_arr(target["side_tag"])
    active = (mcat_arr == "card") & (~half_arr)
    out = target[SIDE_KEYS].copy()
    out["foul_supply_demand_edge"] = _project_vec(dh, da, mcat_arr, kind_arr, tt_arr, half_arr, sign_arr, "card")
    out["foul_supply_demand_edge_valid"] = val & active
    return out


def build_f2_features(decisions: pd.DataFrame, db_path: Path = DB_PATH) -> pd.DataFrame:
    """临场只读 fd_matches 与 web_odds_5d，计算正式选单所需 F2（大库临场走毫秒级只读累计态缓存）。"""
    missing = [c for c in SIDE_KEYS if c not in decisions]
    if missing:
        raise ValueError(f"决策表缺少旁路完整合同键: {missing}")
    if decisions.duplicated(SIDE_KEYS).any():
        raise ValueError("决策旁路完整键不唯一")
    dec_times = _as_time(decisions["decision_as_of_utc"])
    if dec_times.isna().any():
        raise ValueError("决策时点缺失或无效")
    min_dec_ns = int(dec_times.astype("int64").min()) if len(dec_times) else 0
    db_file = Path(db_path)
    is_large_db = db_file.stat().st_size >= 1024 * 1024
    target_fids = sorted({_norm_match_id(v) for v in decisions["match_id"].tolist() if _norm_match_id(v)})

    with open_readonly_db(db_file) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"fd_matches", "web_odds_5d"}.issubset(tables):
            raise ValueError("主库缺少 F2 所需表 fd_matches/web_odds_5d")
        # 仅按目标 match_id 点查 web_odds_5d，避免全表扫 6,940 行。
        if target_fids:
            marks = ",".join("?" for _ in target_fids)
            odds = pd.read_sql_query(
                f"SELECT fixture_id, fd_match_id FROM web_odds_5d WHERE CAST(fixture_id AS TEXT) IN ({marks})",
                conn, params=target_fids,
            )
        else:
            odds = pd.DataFrame(columns=["fixture_id", "fd_match_id"])

        # 线上未开赛小批次（无 web_odds_5d 映射且决策时点晚于全部完赛 FD）：优先秒命只读累计态缓存。
        if is_large_db and len(decisions) <= 200 and odds.empty:
            import joblib
            # 目标场映射已实时点查，累计态仅依赖下方慢路径读取的 FD 列。
            db_stat = history_digest(conn, "fd_matches", _F2_COLS)
            if _F2_STATE_CACHE.is_file():
                try:
                    cached = joblib.load(_F2_STATE_CACHE)
                    if (
                        isinstance(cached, dict)
                        and cached.get("schema_ver") == F2_CACHE_SCHEMA_VER
                        and cached.get("db_path") == str(db_file.resolve())
                        and cached.get("db_stat") == db_stat
                        and min_dec_ns >= int(cached.get("max_ready_ns", 1 << 62))
                    ):
                        return _compute_f2_from_state(decisions, cached["lg_f2"], cached["tm_f2"])
                except Exception:
                    pass
        fd = pd.read_sql_query(f"SELECT {','.join(_F2_COLS)} FROM fd_matches", conn)

    # 大库首次冷启动或库更新后，顺手构建轻量只读累计态（仅几 KB），供当日后续所有临场波次秒读。
    if is_large_db and len(decisions) <= 200 and odds.empty and not fd.empty:
        import os
        import joblib
        fd_tmp = fd.copy()
        fd_tmp["_ready"] = _as_time(fd_tmp["kickoff_utc"]) + pd.Timedelta(minutes=150)
        fd_tmp = fd_tmp.loc[fd_tmp["_ready"].notna()]
        if not fd_tmp.empty:
            fd_tmp["_ready_ns"] = fd_tmp["_ready"].astype("int64")
            # 与慢路径共用同一套 11v11 合格判定，绝不对缺失红牌静默填零。
            valid_ready = fd_tmp.loc[eligible_fd_f2_rows(fd_tmp)]
            max_ready_ns = int(valid_ready["_ready_ns"].max()) if not valid_ready.empty else 0
            if max_ready_ns and min_dec_ns >= max_ready_ns:
                lg_f2: dict[str, list[float]] = {}
                tm_f2: dict[tuple[str, str], list[float]] = {}
                canon_cache: dict[tuple[str, str], str] = {}
                for lg, ht_raw, at_raw, hf, af, hy, ay in valid_ready[
                    ["league", "home_team", "away_team", "hf", "af", "hy", "ay"]
                ].itertuples(index=False, name=None):
                    hf_v, af_v, hy_v, ay_v = float(hf), float(af), float(hy), float(ay)
                    hk = (lg, ht_raw)
                    ht = canon_cache.get(hk)
                    if ht is None:
                        ht = _canon_team(ht_raw, lg)
                        canon_cache[hk] = ht
                    ak = (lg, at_raw)
                    at = canon_cache.get(ak)
                    if at is None:
                        at = _canon_team(at_raw, lg)
                        canon_cache[ak] = at
                    l2 = lg_f2.setdefault(lg, [0.0, 0.0, 0.0])
                    l2[0] += hy_v + ay_v; l2[1] += hf_v + af_v; l2[2] += 1.0
                    th = tm_f2.setdefault((lg, ht), [0.0, 0.0, 0])
                    th[0] += hf_v; th[1] += af_v; th[2] += 1
                    ta = tm_f2.setdefault((lg, at), [0.0, 0.0, 0])
                    ta[0] += af_v; ta[1] += hf_v; ta[2] += 1
                try:
                    _F2_STATE_CACHE.parent.mkdir(parents=True, exist_ok=True)
                    tmp = _F2_STATE_CACHE.with_name(f".v33_f2_state.{os.getpid()}.tmp")
                    joblib.dump({
                        "schema_ver": F2_CACHE_SCHEMA_VER, "db_path": str(db_file.resolve()),
                        "db_stat": db_stat, "max_ready_ns": max_ready_ns,
                        "lg_f2": lg_f2, "tm_f2": tm_f2,
                    }, tmp)
                    os.replace(tmp, _F2_STATE_CACHE)
                except OSError:
                    pass
                return _compute_f2_from_state(decisions, lg_f2, tm_f2)

    computed = compute_micro_features(decisions, fd, web_odds=odds)
    return computed[[*SIDE_KEYS, "foul_supply_demand_edge", "foul_supply_demand_edge_valid"]]


def build_track_sidecar(
    track: str, dataset_path: Path | None = None, db_path: Path = DB_PATH, out_path: Path | None = None,
) -> pd.DataFrame:
    """直接读取现有早盘/临场 Parquet，补齐旁路键并写入研究目录。"""
    if track not in {"early", "live"}:
        raise ValueError("track 只能是 early 或 live")
    source = dataset_path or DATASETS_DIR / (
        "big5_v32_early1900_dataset.parquet" if track == "early" else "big5_v32_live_t20_dataset.parquet"
    )
    decisions = pd.read_parquet(source, use_threads=False).copy()
    if "track" not in decisions:
        decisions["track"] = track
    if "decision_as_of_utc" not in decisions:
        candidates = (("actual_decision_as_of_utc", "cutoff_1900_utc", "kickoff_utc") if track == "early"
                      else ("actual_decision_as_of_utc", "cutoff_t20_utc", "kickoff_utc"))
        source_col = next((c for c in candidates if c in decisions), None)
        if source_col is None:
            raise ValueError(f"{source} 缺少真实 {track} 决策时间列")
        if source_col == "kickoff_utc":
            ko = _as_time(decisions["kickoff_utc"])
            decisions["decision_as_of_utc"] = (ko - pd.Timedelta(minutes=20)) if track == "live" else (ko - pd.Timedelta(hours=3))
        else:
            decisions["decision_as_of_utc"] = decisions[source_col]
    if "target_team" not in decisions:
        market = decisions["market_key"].fillna("").astype(str)
        decisions["target_team"] = np.select([market.str.startswith("home_"), market.str.startswith("away_")],
                                             ["home", "away"], default="")
    if "snapshot_id" not in decisions:
        decisions["snapshot_id"] = (decisions["match_id"].astype(str) + ":" +
                                    decisions["decision_as_of_utc"].astype(str) + ":" + track)
        decisions["snapshot_id_derived"] = True
    else:
        decisions["snapshot_id_derived"] = False
    output = out_path or OUT_PATH.with_name(f"v33_micro_sidecar_{track}.parquet")
    result = build_micro_features(decisions, db_path=db_path, out_path=None)
    result["snapshot_id_derived"] = decisions["snapshot_id_derived"].to_numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    return result
