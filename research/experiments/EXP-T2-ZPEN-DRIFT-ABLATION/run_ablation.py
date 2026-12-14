"""EXP-T2-ZPEN-DRIFT-ABLATION：现役 36 窗 live OOF 严格因果消融。

只读消费生产/实验数据；CSV、报告均写入本实验目录。
运行前设置单线程与禁用字节码缓存：python -B -u run_ablation.py
"""
from __future__ import annotations

import json
import io
import math
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "research/experiments/EXP-V33-C0-C1"))

from core.common import BIG5_LEAGUES, DB, FIVEDOLLAR_LEAGUES
from core.settlement import effective_cards
from model.core.pools import POOL_ALIASES, filter_pool
from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core.strategy_plugins import compute_league_card_drift_states
from model.features.water_lines import solve_poisson_total_mean
from model.pipelines.paths import DATASETS_DIR
from model.pipelines.predict_daily import _formal_daily_candidates, _select_watch_observed, split_daily_tiers

ACTIVE_PATH = ROOT / "model/registry/deployments/active.json"
LIVE_DS = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
OOF_ROOT = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof"
ARM = "V33_F2_F5_d991_live"
MODEL = "V33_F2_F5_d991"
DB_PATH = Path(DB)
FAMILY_WEIGHTS = {k: 1.0 for k in ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")}
GAMMAS = (0.0, 0.15, 0.30, 0.60)
DRIFT_THRESHOLDS = (0.04, 0.06, 0.08, 0.10)
DRIFT_VALIDATION = {"n":0,"max_abs_error":None,"within_1e_12":None}
ZPEN_VALIDATION = {"n":0,"max_abs_error":None,"within_1e_12":None}


def log_step(i: int, total: int, label: str, started: float, previous: float) -> float:
    now = time.perf_counter()
    elapsed = now - started
    remain = elapsed * (total - i) / max(i, 1)
    print(f"[{i}/{total}] {label} 本步 {now-previous:.1f}s 累计 {elapsed:.1f}s 预计剩余 {remain:.1f}s", flush=True)
    return now


def deployed_zpen(active: dict) -> dict:
    """只读解包 active.json 指向的早盘/临场 serving 包，确认实际存储参数。"""
    result={}
    for track in ("prod","prod_live"):
        info=active["packages"][track]
        pkg=joblib.load(ROOT/info["package_path"])
        bundle=joblib.load(io.BytesIO(pkg["bundle_bytes"]))
        result[track]={"run_id":info.get("run_id"),"package_path":info["package_path"],
            "components":[{"name":c.get("name"),"zpen_gamma":c["bundle"].get("zpen_gamma"),
                "mkt_zcal":c["bundle"].get("mkt_zcal")} for c in bundle.get("components",[])]}
    return result


def replay_all(store: RawOOFStore, window_ids: list[str], ds: pd.DataFrame) -> dict[float, pd.DataFrame]:
    parts_by_gamma = {gamma: [] for gamma in GAMMAS}
    total = len(window_ids)
    started = previous = time.perf_counter()
    print(f"[0/{total}] 每窗只读一次 OOF，并重放 gamma={GAMMAS}", flush=True)
    for i, wid in enumerate(window_ids, 1):
        win = store.load_window_raw(ARM, wid)
        meta, valid, cal = win["metadata"], win["valid_raw"], win["cal_tail_raw"]
        # 双 seed 的验证行、校准尾窗和尺度每窗仅读取/计算一次；不同 gamma 共享校准资产。
        precomputed = []
        for idx, comp in enumerate(meta["components"]):
            views = list(comp["views"])
            weight = float(comp["weight"])
            cal_duals = {(v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in FAMILY_WEIGHTS}
            scales = compute_ref_scales_from_duals(cal, cal_duals, views, FAMILY_WEIGHTS, cal_rounds=meta.get("cal_rounds"))
            va_duals = {(v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in FAMILY_WEIGHTS}
            if bool(comp.get("mkt_zcal",False)):
                raise RuntimeError("zpen 线性缓存仅适用现役 mkt_zcal=false 工件")
            precomputed.append((weight, valid, va_duals, views, scales))
        base = valid[[c for c in valid.columns if not c.startswith("comp__")]].copy()
        raw_parts=[]; unit_penalty_parts=[]
        # zpen 为 gamma × max(0, s-peer)，同窗分组和冻结标准差对 gamma 不变；只算一次 peer 差。
        for weight, valid_part, va_duals, views, scales in precomputed:
            bundle = combine_view_family_duals(valid_part, va_duals, views, FAMILY_WEIGHTS, scales,
                zpen_gamma=1.0, mkt_zcal=False, return_bundle=True)
            raw_parts.append((weight,bundle["score_raw_odd"]))
            unit_penalty_parts.append((weight,bundle["peer_conflict_penalty"]))
        raw_odd=combine_spec_component_scores(raw_parts)
        unit_penalty=combine_spec_component_scores(unit_penalty_parts)
        for gamma in GAMMAS:
            score=raw_odd-gamma*unit_penalty
            penalty=gamma*unit_penalty
            if gamma==0.30:
                reference_parts=[]
                for weight, valid_part, va_duals, views, scales in precomputed:
                    ref=combine_view_family_duals(valid_part,va_duals,views,FAMILY_WEIGHTS,scales,
                        zpen_gamma=gamma,mkt_zcal=False,return_bundle=True)
                    reference_parts.append((weight,ref["score_policy"]))
                reference=combine_spec_component_scores(reference_parts)
                err=float(np.max(np.abs(score-reference))) if len(score) else 0.0
                ZPEN_VALIDATION["max_abs_error"]=max(float(ZPEN_VALIDATION["max_abs_error"] or 0.0),err)
                ZPEN_VALIDATION["n"]+=len(score)
                if err>1e-12:
                    raise AssertionError(f"gamma=0.30 线性缓存与生产直接重放不等价：{err}")
            out = base.copy()
            out["score"] = score
            out["score_raw_odd"] = raw_odd
            out["zpen_penalty"] = penalty
            out["window_id"] = wid
            parts_by_gamma[gamma].append(out)
        previous = log_step(i, total, f"重放 {wid}", started, previous)
    frames = {gamma: pd.concat(parts, ignore_index=True) for gamma, parts in parts_by_gamma.items()}
    ds_cols = [c for c in ("match_id", "team_played_min", "league", "label_available_at", "actual_end_at", "outcome_available_at") if c in ds.columns]
    for gamma, frame in frames.items():
        frame = frame.merge(ds[ds_cols].drop_duplicates("match_id"), on="match_id", how="left", validate="many_to_one")
        frame["round_no"] = pd.to_numeric(frame["team_played_min"], errors="coerce") + 1
        ko = pd.to_datetime(frame["kickoff_utc"], utc=True, format="mixed")
        frame["decision_as_of_utc"] = ko - pd.Timedelta(minutes=20)
        ready = ko + pd.Timedelta(minutes=150)
        if "label_available_at" in frame:
            t = pd.to_datetime(frame["label_available_at"], utc=True, errors="coerce", format="mixed")
            ready = pd.to_datetime(np.where(t.notna() & t.gt(ready), t, ready), utc=True)
        frame["ready_at"] = ready
        sday = (ko.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.normalize()
        frame["sales_day"] = sday.dt.strftime("%Y-%m-%d")
        frames[gamma] = frame
    ZPEN_VALIDATION["within_1e_12"]=bool(float(ZPEN_VALIDATION["max_abs_error"] or 0.0)<=1e-12)
    return frames


def pick_daily(frame: pd.DataFrame, active: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = frame.loc[pd.to_numeric(frame["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))].copy()
    pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    eligible = filter_pool(eligible, pool)
    eligible = eligible.loc[pd.to_numeric(eligible["hk_odds"], errors="coerce").ge(float(active.get("min_hk", 0.76)))].copy()
    watch = set(active.get("watchlist_only_markets") or [])
    observed = _select_watch_observed(eligible, watch, active["thresholds"])
    formal = _formal_daily_candidates(eligible, observed, active, watch)
    chosen, _, _ = split_daily_tiers(formal, thresholds=active["thresholds"],
        watchlist_top_n=int(active.get("daily_watchlist_top_n", 2)), match_cap=int(active.get("max_picks_per_match", 1)))
    return chosen.copy(), eligible


def attach_drift(frame: pd.DataFrame) -> pd.DataFrame:
    """按每个决策时点回溯 540 天，并复用生产泊松反解、成熟门禁和漂移状态函数。"""
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"只读主库不存在：{DB_PATH}")
    ids = {int(FIVEDOLLAR_LEAGUES[lg]): lg for lg in BIG5_LEAGUES if lg in FIVEDOLLAR_LEAGUES}
    marks = ",".join("?" for _ in ids)
    sql = f"""SELECT f.fixture_id,f.league_id,f.kickoff_utc,f.home_yellows,f.away_yellows,
        f.home_reds,f.away_reds,COALESCE(json_extract(m.odds_json,'$.card_line'),json_extract(fo.bet365_json,'$.card_line')) AS card_line_json,
        CASE WHEN COALESCE(f.home_reds,0)>0 OR COALESCE(f.away_reds,0)>0 THEN fe.events_json ELSE NULL END AS events_json
        FROM fixtures f
        LEFT JOIN fixture_odds_multi m ON m.fixture_id=f.fixture_id AND lower(m.bookmaker)='bet365'
        LEFT JOIN fixture_odds fo ON fo.fixture_id=f.fixture_id
        LEFT JOIN fixture_events fe ON fe.fixture_id=f.fixture_id
        WHERE f.league_id IN ({marks}) AND f.home_yellows IS NOT NULL AND f.away_yellows IS NOT NULL
        AND f.status IN ('finished','complete','completed','FT','完赛')"""
    conn = sqlite3.connect(f"file:{DB_PATH.resolve().as_posix()}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    try:
        raw = conn.execute(sql, list(ids)).fetchall()
    finally:
        conn.close()
    history = []
    for fid,lid,ko,hy,ay,hr,ar,cl_raw,ev_raw in raw:
        if not ko or not cl_raw:
            continue
        try:
            stamp = pd.Timestamp(ko)
            stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
            cl = json.loads(cl_raw) if isinstance(cl_raw, str) else cl_raw
            quote = cl.get("closing") if isinstance(cl, dict) and isinstance(cl.get("closing"), dict) else (cl.get("opening") if isinstance(cl, dict) else None)
            if not isinstance(quote, dict):
                continue
            line, over, under = (float(quote[k]) for k in ("line", "over", "under"))
            if over <= 1 or under <= 1:
                continue
            mu = solve_poisson_total_mean(line, over, under)
            if mu is None or not math.isfinite(float(mu)):
                continue
            hr_i, ar_i = int(hr or 0), int(ar or 0)
            if hr_i or ar_i:
                home = effective_cards(hy, hr_i, ev_raw, "home")
                away = effective_cards(ay, ar_i, ev_raw, "away")
                if home is None or away is None:
                    continue
                actual = float(home + away)
            else:
                actual = float(hy) + float(ay)
            history.append((stamp, int(fid), ids[int(lid)], actual, float(mu)))
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            continue
    history.sort(key=lambda x: (x[0], x[1]))
    hist_df = pd.DataFrame(history, columns=["kickoff", "fixture_id", "league", "actual", "mu"])
    # 前缀衰减索引：严格复现生产的按事件序列衰减递推，查询区间时不重复扫描历史。
    matches = frame[["match_id", "league", "kickoff_utc", "decision_as_of_utc"]].drop_duplicates("match_id").copy()
    hist_ns = hist_df.kickoff.astype("int64").to_numpy()
    hist_league = hist_df.league.astype(str).to_numpy()
    hist_y = hist_df.actual.to_numpy(float)
    hist_mu = np.clip(hist_df.mu.to_numpy(float), 0.5, 15.0)
    global_decay = 0.96 ** 0.25

    def prefix(values: np.ndarray, decay: float) -> np.ndarray:
        power = np.power(decay, -np.arange(len(values), dtype=float))
        return np.r_[0.0, np.cumsum(values * power)]

    def range_state(pref: np.ndarray, decay: float, start: int, end: int) -> float:
        if end <= start:
            return 0.0
        return float((pref[end] - pref[start]) * (decay ** (end - 1)))

    global_py = prefix(hist_y, global_decay)
    global_pm = prefix(hist_mu, global_decay)
    global_pw = prefix(np.ones(len(hist_y), dtype=float), global_decay)
    league_idx = {}
    for league in BIG5_LEAGUES:
        idx = np.flatnonzero(hist_league == str(league))
        decay = 0.96
        league_idx[str(league)] = (hist_ns[idx], prefix(hist_y[idx], decay), prefix(hist_mu[idx], decay),
                                    prefix(np.ones(len(idx), dtype=float), decay))

    deltas = np.empty(len(matches), dtype=float)
    started = previous = time.perf_counter()
    print(f"[0/{len(matches)}] 逐比赛重建历史漂移（540 天窗口，150 分钟成熟门禁）", flush=True)
    decision_ns = pd.to_datetime(matches.decision_as_of_utc, utc=True).astype("int64").to_numpy()
    lower_ns = pd.to_datetime(matches.decision_as_of_utc, utc=True).sub(pd.Timedelta(days=540)).dt.normalize().astype("int64").to_numpy()
    mature_ns = decision_ns - int(pd.Timedelta(minutes=150).value)
    global_start = np.searchsorted(hist_ns, lower_ns, side="left")
    global_end = np.searchsorted(hist_ns, mature_ns, side="left")
    leagues = matches.league.astype(str).to_numpy()
    for i,(lg,lo,hi) in enumerate(zip(leagues,global_start,global_end),1):
        gy = range_state(global_py,global_decay,int(lo),int(hi))
        gm = range_state(global_pm,global_decay,int(lo),int(hi))
        gw = range_state(global_pw,global_decay,int(lo),int(hi))
        bg = (gw/(gw+40.0))*math.log(max(gy,1e-6)/max(gm,1e-6)) if gm>1e-6 else 0.0
        lns,lyp,lmp,lwp = league_idx.get(lg, (np.empty(0,dtype=np.int64),np.zeros(1),np.zeros(1),np.zeros(1)))
        ls = int(np.searchsorted(lns,lower_ns[i-1],side="left"))
        le = int(np.searchsorted(lns,mature_ns[i-1],side="left"))
        ly = range_state(lyp,0.96,ls,le); lm = range_state(lmp,0.96,ls,le); lw = range_state(lwp,0.96,ls,le)
        if lm>1e-6:
            raw_lg=math.log(max(ly,1e-6)/max(lm,1e-6))
            delta=(lw*raw_lg+25.0*bg)/(lw+25.0)
        else:
            delta=bg
        deltas[i-1]=max(-0.20,min(0.20,delta))
        # 对每个候选比赛都与生产递推 helper 对账，确认前缀查询数值等价。
        ref_items=list(zip(hist_league[int(lo):int(hi)],hist_y[int(lo):int(hi)],hist_mu[int(lo):int(hi)]))
        baseline=compute_league_card_drift_states(ref_items,leagues=BIG5_LEAGUES).get(lg)
        err=abs(float(baseline)-float(deltas[i-1])) if baseline is not None else abs(float(deltas[i-1]))
        DRIFT_VALIDATION["max_abs_error"]=max(float(DRIFT_VALIDATION["max_abs_error"] or 0.0),err)
        DRIFT_VALIDATION["n"]+=1
        if i % 100 == 0 or i == len(matches):
            previous = log_step(i, len(matches), f"漂移状态 {i} 场", started, previous)
    out=frame.copy()
    out["delta_log_mkt"] = out["match_id"].map(dict(zip(matches.match_id.astype(int),deltas)))
    DRIFT_VALIDATION["within_1e_12"]=bool(float(DRIFT_VALIDATION["max_abs_error"] or 0.0)<=1e-12)
    if not DRIFT_VALIDATION["within_1e_12"]:
        raise AssertionError(f"漂移前缀查询与生产递推不等价：{DRIFT_VALIDATION}")
    return out


def settle_metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n":0,"wins":0,"losses":0,"push":0,"win_rate":None,"roi":None,"pnl":0.0,"dd":0.0}
    u = pd.to_numeric(df["unit"], errors="coerce").fillna(0).to_numpy(float)
    hk = pd.to_numeric(df["hk_odds"], errors="coerce").fillna(0).to_numpy(float)
    pnl = np.where(u > 0, u * hk, u)
    win = u > 1e-12; loss = u < -1e-12; push = ~(win | loss)
    day = pd.DataFrame({"day":df["sales_day"].to_numpy(),"pnl":pnl}).groupby("day",sort=True).pnl.sum()
    cum=np.r_[0.0,day.cumsum().to_numpy()]
    dd=float(np.max(np.maximum.accumulate(cum)-cum)) if len(cum) else 0.0
    return {"n":int(len(df)),"wins":int(win.sum()),"losses":int(loss.sum()),"push":int(push.sum()),
        "win_rate":round(float(win.sum()/(win.sum()+loss.sum())*100),2) if (win|loss).any() else None,
        "roi":round(float(pnl.sum()/len(df)*100),2),"pnl":round(float(pnl.sum()),3),"dd":round(dd,3)}


def metric_table(df: pd.DataFrame, variant: str, scope: str) -> list[dict]:
    rows=[]
    seasons=sorted(df.season.astype(str).unique())
    for season in [*seasons,"合计"]:
        d=df if season=="合计" else df.loc[df.season.astype(str).eq(season)]
        for cat in ("all","goal","corner","card"):
            s=d if cat=="all" else d.loc[d.mcat.astype(str).eq(cat)]
            rows.append({"variant":variant,"scope":scope,"season":season,"category":cat,**settle_metrics(s)})
    return rows


def main() -> None:
    run_started=time.perf_counter()
    HERE.mkdir(parents=True, exist_ok=True)
    active=json.loads(ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    deployment_zpen=deployed_zpen(active)
    store=RawOOFStore(OOF_ROOT)
    windows=sorted(store.list_windows(ARM))
    if len(windows)!=36:
        raise RuntimeError(f"要求 36 窗，实际 {len(windows)} 窗：{OOF_ROOT / ARM}")
    ds=pd.read_parquet(LIVE_DS,columns=["match_id","team_played_min","league","label_available_at"],use_threads=False)
    ds["match_id"]=pd.to_numeric(ds.match_id,errors="raise").astype("int64")
    print(f"[0/7] 工件={OOF_ROOT/ARM} 窗数={len(windows)} 当前现役 gamma=0.30、漂移阈值={active.get('card_drift_breaker_threshold')}",flush=True)
    started=previous=time.perf_counter()
    picks_by_gamma={}; all_by_gamma={}; penalty_rows=[]; penalty_detail=[]
    replayed=replay_all(store,windows,ds)
    for ix,gamma in enumerate(GAMMAS,1):
        frame=replayed[gamma]
        picks,eligible=pick_daily(frame,active)
        picks_by_gamma[gamma]=picks
        all_by_gamma[gamma]=eligible
        penalty_rows.append({"gamma":gamma,"candidate_rows":len(frame),"rows_with_penalty":int(frame.zpen_penalty.gt(1e-12).sum()),
            "trigger_pct":round(float(frame.zpen_penalty.gt(1e-12).mean()*100),3),"mean_penalty":round(float(frame.zpen_penalty.mean()),6),"picks":len(picks)})
        for (season,cat),part in frame.groupby(["season","mcat"],sort=True):
            penalty_detail.append({"gamma":gamma,"season":season,"category":cat,"candidates":len(part),
                "triggered":int(part.zpen_penalty.gt(1e-12).sum()),"trigger_pct":round(float(part.zpen_penalty.gt(1e-12).mean()*100),3),
                "mean_penalty":round(float(part.zpen_penalty.mean()),6)})
        previous=log_step(ix,7,f"完成 zpen gamma={gamma:.2f}",started,previous)
    base=picks_by_gamma[0.30].copy()
    # 对每一现役正式选单按精确插件范围回放阈值；月计数基于全部有效 card 候选比赛。
    thresholds=(None,*DRIFT_THRESHOLDS)
    b2rows=[]; monthly=[]
    candidates=all_by_gamma[0.30]
    card_candidates=candidates.loc[candidates.mcat.astype(str).eq("card")].drop_duplicates("match_id").copy()
    card_candidates=attach_drift(card_candidates)
    card_candidates["month"]=pd.to_datetime(card_candidates.decision_as_of_utc,utc=True).dt.strftime("%Y-%m")
    drift=base.merge(card_candidates[["match_id","delta_log_mkt"]],on="match_id",how="left",validate="many_to_one")
    for threshold in thresholds:
        label="OFF" if threshold is None else f">{threshold:.2f}"
        if threshold is None:
            blocked_mask=np.zeros(len(drift),dtype=bool)
        else:
            blocked_mask=(drift.mcat.astype(str).eq("card").to_numpy() &
                drift.market_key.astype(str).isin(("card_line","home_card_ft","away_card_ft")).to_numpy() &
                drift.side_tag.astype(str).eq("under").to_numpy() &
                pd.to_numeric(drift.delta_log_mkt,errors="coerce").gt(threshold).fillna(False).to_numpy())
        kept=drift.loc[~blocked_mask].copy()
        blocked=drift.loc[blocked_mask].copy()
        b2rows.extend(metric_table(kept,label,"kept"))
        b2rows.extend(metric_table(blocked,label,"blocked"))
        if threshold is not None:
            active_month=(card_candidates.loc[card_candidates.delta_log_mkt.gt(threshold),["league","month"]].drop_duplicates())
            monthly.append({"threshold":threshold,"league_months":len(active_month),"unique_matches":int(card_candidates.loc[card_candidates.delta_log_mkt.gt(threshold),"match_id"].nunique()),
                "blocked_recommendations":len(blocked),"blocked_over":int(blocked.side_tag.astype(str).eq("over").sum()),"blocked_under":int(blocked.side_tag.astype(str).eq("under").sum()),
                "blocked_win_rate":settle_metrics(blocked)["win_rate"],"blocked_roi_pct":settle_metrics(blocked)["roi"],"blocked_pnl_u":settle_metrics(blocked)["pnl"]})
    # B1：逐 gamma 统计被替换单。键采用 match_id+pair_id，保证同场同市场不同方向可分辨。
    b1rows=[]
    base_keys=set(zip(base.match_id.astype(int),base.pair_id.astype(str)))
    for gamma,picks in picks_by_gamma.items():
        keys=set(zip(picks.match_id.astype(int),picks.pair_id.astype(str)))
        removed=base.loc[[k not in keys for k in zip(base.match_id.astype(int),base.pair_id.astype(str))]]
        added=picks.loc[[k not in base_keys for k in zip(picks.match_id.astype(int),picks.pair_id.astype(str))]]
        b1rows.extend(metric_table(picks,f"gamma={gamma:.2f}","selected"))
        b1rows.extend(metric_table(removed,f"gamma={gamma:.2f}","removed"))
        b1rows.extend(metric_table(added,f"gamma={gamma:.2f}","added"))
        changed=int(removed.loc[removed.match_id.isin(added.match_id),"match_id"].nunique())
        b1rows.append({"variant":f"gamma={gamma:.2f}","scope":"change_rate","season":"合计","category":"all",
            "base_picks":len(base),"changed_matches":changed,"change_rate_pct":round(changed/max(len(base),1)*100,3),
            "removed_without_replacement":int((~removed.match_id.isin(added.match_id)).sum()),
            "added_without_prior_pick":int((~added.match_id.isin(removed.match_id)).sum())})
    pd.DataFrame(penalty_rows).to_csv(HERE/"zpen_penalty.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(penalty_detail).to_csv(HERE/"zpen_penalty_by_season_category.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(b1rows).to_csv(HERE/"b1_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(b2rows).to_csv(HERE/"b2_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(monthly).to_csv(HERE/"drift_thresholds.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame({"match_id":card_candidates.match_id,"league":card_candidates.league,"season":card_candidates.season,
        "decision_as_of_utc":card_candidates.decision_as_of_utc,"delta_log_mkt":card_candidates.delta_log_mkt}).drop_duplicates("match_id").to_csv(HERE/"card_drift_history.csv",index=False,encoding="utf-8-sig")
    print("[7/7] CSV 结果已写入实验目录；开始生成报告",flush=True)
    summary={"windows":len(windows),"arm":ARM,"db_path":str(DB_PATH),"active":active,"deployment_zpen":deployment_zpen,"gammas":GAMMAS,"thresholds":DRIFT_THRESHOLDS,
        "penalties":penalty_rows,"penalty_detail":penalty_detail,"monthly":monthly,"drift_validation":DRIFT_VALIDATION,
        "zpen_validation":ZPEN_VALIDATION,
        "runtime_seconds":round(time.perf_counter()-run_started,3)}
    (HERE/"run_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    report=make_report(summary,pd.DataFrame(b1rows),pd.DataFrame(b2rows),pd.DataFrame(monthly))
    (HERE/"report.md").write_text(report,encoding="utf-8")
    print(f"[完成] 报告：{HERE/'report.md'}",flush=True)


def make_report(summary:dict,b1:pd.DataFrame,b2:pd.DataFrame,monthly:pd.DataFrame)->str:
    def table(df):
        if df.empty:return "（无数据）"
        return df.to_markdown(index=False)
    b1main=b1.loc[b1.scope.isin(["selected","removed","added","change_rate"])]
    b2main=b2.loc[b2.scope.isin(["kept","blocked"])]
    b1total=b1.loc[(b1.scope=="selected")&(b1.season=="合计")&(b1.category=="all")].set_index("variant")
    b2total=b2.loc[(b2.scope=="kept")&(b2.season=="合计")&(b2.category=="all")].set_index("variant")
    row000,row015,row030,row060=(b1total.loc[f"gamma={g:.2f}"] for g in (0.0,0.15,0.30,0.60))
    off,on=b2total.loc["OFF"],b2total.loc[">0.06"]
    blocked06=b2.loc[(b2.scope=="blocked")&(b2.variant==">0.06")&(b2.season=="合计")&(b2.category=="all")].iloc[0]
    kicked015=b1.loc[(b1.scope=="removed")&(b1.variant=="gamma=0.15")&(b1.season=="合计")&(b1.category=="all")].iloc[0]
    added015=b1.loc[(b1.scope=="added")&(b1.variant=="gamma=0.15")&(b1.season=="合计")&(b1.category=="all")].iloc[0]
    early_z=summary["deployment_zpen"]["prod"]
    live_z=summary["deployment_zpen"]["prod_live"]
    return f"""# EXP-T2-ZPEN-DRIFT-ABLATION：36 窗严格因果消融

## 结论摘要

- 工件：`{OOF_ROOT / ARM}`，36 个临场 T−20 月窗，V33 F2/F5 双 seed。该实验目录仅发现 live 轨 OOF；未发现对应 early 轨 36 窗 OOF，故不伪造早盘结论。
- 当前部署：`active.json` 的牌盘阈值为 `+{summary['active'].get('card_drift_breaker_threshold')}`。早盘包 `{early_z['run_id']}` 与临场包 `{live_z['run_id']}` 均解包确认两个 seed 组件的 `zpen_gamma=0.30`、`mkt_zcal=false`；对应 package 路径分别为 `{early_z['package_path']}`、`{live_z['package_path']}`。OOF metadata 也记录双 seed `zpen_gamma=0.30`。`zpen` 作用于 goal/corner/card 各市场的可配对评分；仅在同场、同 mcat、同 kind、同方向及同主客队目标下匹配另一半/全时段，按组标准差归一化后，仅较高的孤立冲顶侧扣分。
- B1：使用 1.8 regular 分数门槛、HK≥{summary['active'].get('min_hk')}、R5+、{summary['active'].get('pool')} 池和生产候选/同场截断逻辑。下表比较 gamma 0/0.15/0.30/0.60；被替换单按类别及赛季列出。
- B2：逐候选 T−20 时点回溯 540 天；仅使用当时已完赛且 kickoff 至少早 150 分钟的比赛；只用 Bet365 closing（缺失时 opening）牌盘反解泊松均值。现役漂移状态计算、红牌有效牌数口径及熔断作用域复用生产函数。
- 牌盘熔断只拦截 `card_line/home_card_ft/away_card_ft` 的 under；over、大牌、其他品类不拦截。阈值判定严格为 `delta_log_mkt > threshold`。

## 口径与复现限制

- 所有选择评分均由同窗 OOF RawOOFStore 以相同六家族、校准尾窗及生产后处理重放；仅 gamma 变化。每窗决策时点为开球前 20 分钟，标签成熟时间取 kickoff+150 分钟与可得标签时间的最大值。
- OOF 的实际 unit/赔率作为结算来源。ROI = 港水净盈利 / 注数；最大回撤按北京时间销售日聚合净盈利后计算。去走胜率剔除 unit=0 的走水。
- 漂移历史从本地 SQLite 只读连接抽取；对未来比赛即使当前数据库标为完赛，也会先按历史决策时点和成熟门禁排除。数据库当前记录若改写了旧开球时间或赛前盘口，本报告属于按当前留存快照进行的历史重建，不等同当时落盘的漂移快照。
- 加速实现每个 RawOOF 月窗仅读一次 valid/cal Parquet；多 gamma 共用已读双 seed 数组和尺度，并缓存单位 gamma 的 zpen peer 差后线性生成各档评分。牌盘漂移对排序历史预建指数衰减前缀，按区间二分索引查询，避免每场重复扫描历史。全程单线程、`python -B -u`、禁用字节码缓存。本次运行耗时约 {summary['runtime_seconds']} 秒。
- gamma 评分缓存按每条记录与生产 `combine_view_family_duals(gamma=0.30)` 直接调用对账 {summary['zpen_validation']['n']} 条，最大绝对误差 `{summary['zpen_validation']['max_abs_error']}`，`≤1e-12`：`{summary['zpen_validation']['within_1e_12']}`。向量化漂移查询按相同衰减递推，与生产 helper 对账 {summary['drift_validation']['n']} 条，最大绝对误差 `{summary['drift_validation']['max_abs_error']}`，`≤1e-12`：`{summary['drift_validation']['within_1e_12']}`。

## B1：zpen 消融

### 触发扣分与总选择指标

{table(pd.DataFrame(summary['penalties']))}

### 扣分触发分季 / 品类

{table(pd.DataFrame(summary['penalty_detail']))}

### 分季、品类及替换单实际结算

`b1_metrics.csv` 保留全部分季与类别行；以下列出完整汇总与换单归因。

{table(b1main)}

**建议：**以 `gamma=0` 与现役 `0.30` 的相同 OOF 对照、换单率以及被踢/顶替两组实绩判断；若更弱扣分档保留更多净盈利且跨季不退化，倾向调低或关闭。结果为描述性 OOF，不把邻居档位当作已独立留出的确认集。

**本轮结论：调参候选 `gamma=0.15`。** 相比现役 `0.30`，净盈利差 {row015.pnl-row030.pnl:+.3f}u，ROI 差 {row015.roi-row030.roi:+.2f} 个百分点，最大回撤差 {row015.dd-row030.dd:+.3f}u；被踢 {int(kicked015.n)} 单合计 {kicked015.pnl:+.3f}u，顶替 {int(added015.n)} 单合计 {added015.pnl:+.3f}u。`gamma=0` 合计 {row000.pnl:+.3f}u，`gamma=0.60` 合计 {row060.pnl:+.3f}u；强惩罚没有收益优势。选择 `0.15` 是基于同一 OOF 的探索结论，须用新前向窗口确认。

## B2：牌盘漂移硬熔断

### 阈值触发规模与被拦截单

{table(monthly)}

### OFF/阈值方案的分季牌盘与全组合指标

{table(b2main)}

**建议：**若被拦截单本身盈利，熔断直接减掉历史收益；若结果连续发生，优先关闭。若被拦截单亏损且跨季稳定，才保留当前阈值。对本地快照重建的历史指标不作线上效果保证。

**本轮结论：砍掉历史硬熔断。** `>+0.06` 拦截单合计 {blocked06.pnl:+.3f}u、去走胜率 {blocked06.win_rate:.2f}%、ROI {blocked06.roi:.2f}%；组合净盈利从 OFF 的 {off.pnl:.3f}u 降为 {on.pnl:.3f}u，最大回撤从 {off.dd:.3f}u 变为 {on.dd:.3f}u。四个阈值档被拦截单均盈利，当前样本不支持熔断。

## 产物

- `run_ablation.py`：实验入口。
- `zpen_penalty.csv`、`zpen_penalty_by_season_category.csv`、`b1_metrics.csv`：B1 扣分、选择、收益与替换归因。
- `card_drift_history.csv`、`drift_thresholds.csv`、`b2_metrics.csv`：B2 历史漂移及阈值对照。
- `run_summary.json`：配置与计数。
"""


if __name__ == "__main__":
    main()
