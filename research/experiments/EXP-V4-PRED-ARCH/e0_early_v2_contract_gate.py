"""Early V2 E0：只核验数据，不读任何模型 / OOF / 产品收益；失败回执不可解锁 E1。

从研究仓库执行 python -B -m research.experiments.EXP-V4-PRED-ARCH.e0_early_v2_contract_gate
--engineering-root <工程 worktree> [--asset-root <含 artifacts/、output/ 的本机项目根目录>]。
"""
import argparse
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from products.settlement import five_state_geometry
from scripts import kaggle_m3_six_cell_map as base

ROOT = Path(__file__).resolve().parents[3]
RECEIPTS = Path(__file__).resolve().parent / "receipts"
MANIFEST = "research/experiments/EXP-V4-EARLY-CONTRACT-V2/receipts/early_contract_v2_manifest.json"
ENG = "a4c2e2e4c5b057170bc3e9bc3ff571ab2b0b026d"
KEY = ["match_id", "market_key", "side_tag"]
FIFA = ["fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir"]
COACH = ["new_coach_w5_dir", "continuity_w_dir"]
FIXED = ["ev11_rate_edge", "ev11_r5_edge", "rest_days_dir", "games_7d_dir", "games_14d_dir"]
TGT = ["tgt_margin_mean", "tgt_margin_sharpe", "tgt_unit_mean", "tgt_vs_hist_gap"]
REF = ["ref_cards_bayes", "ref_cards_r5", "ref_home_bias_dir", "ref_fouls_bayes", "card_ref_inter", "card_clash_edge"]
XG = ["xg_edge_all", "luck_overperf"]
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
NEW_SHA = "4c13f4ca6871c604a354c113778c3aaaea5e716fb592bd7cf7971af297e663de"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def pinned_text(path, blob_id):
    raw = path.read_bytes()
    normalized = raw.replace(b"\r\n", b"\n")
    # Git 文本检出允许 CRLF；Parquet 一律只能比原始字节。
    header = f"blob {len(normalized)}\0".encode()
    require(hashlib.sha1(header + normalized).hexdigest() == blob_id, f"pinned Git blob mismatch: {path}")
    return raw


def project_features(ordered43):
    cols = list(ordered43)
    require(len(set(cols)) == len(cols) == 43 and set(FIFA + COACH) <= set(cols), "invalid Early 43F")
    return {"new43F": cols, "new37F": [c for c in cols if c not in FIFA + COACH]}


def asset(root, rec, columns=None):
    path = root.joinpath(*PureWindowsPath(rec["path"]).parts)
    require(path.stat().st_size == rec["bytes"], f"asset size mismatch: {path}")
    raw = path.read_bytes()  # 只读一次原文件；验签和解码使用同一份不可变字节。
    require(hashlib.sha256(raw).hexdigest() == rec["sha256"], f"asset SHA mismatch: {path}")
    p = pq.ParquetFile(pa.BufferReader(raw))
    require(p.metadata.num_rows == rec["rows"] and p.schema_arrow.names == rec["column_names"]
            and len(p.schema_arrow.names) == rec["columns"], f"asset schema/shape mismatch: {path}")
    require(pa.types.is_int64(p.schema_arrow.field("match_id").type), f"match_id not physical int64: {path}")
    return p.read(columns=columns).to_pandas() if columns != [] else None


def keys(df):
    require(df.match_id.dtype == np.dtype("int64") and df.match_id.gt(0).all(), "match_id not positive signed int64")
    require(not df[KEY].isna().any().any() and not df.duplicated(KEY).any(), "null or duplicate opportunity")
    return pd.MultiIndex.from_frame(df[KEY])


def utc(s):
    t = pd.to_datetime(s, format="mixed", utc=True, errors="raise")
    require(t.notna().all(), "missing UTC")
    return t.dt.as_unit("ns")


def compare(dev, old, cols, expected):
    """逐列同时核对有限值和缺失掩码，并单列暖机季；绝不按行号直接对表。"""
    groups = {c: g for g, cs in (("tgt", TGT), ("authority", FIXED), ("fifa", FIFA),
                                 ("coach", COACH), ("referee", REF), ("xg", XG)) for c in cs}
    rows, fifa_changed = [], np.zeros(len(dev), dtype=bool)
    for c in cols:
        a, b = (df[c].to_numpy(dtype=np.float64, na_value=np.nan) for df in (dev, old))
        require(not (np.isinf(a) | np.isinf(b)).any(), f"infinite feature: {c}")
        na, nb = np.isnan(a), np.isnan(b)
        changed = (a != b) & ~(na & nb)
        if c in FIFA:
            fifa_changed |= changed
        for season in ("ALL", *SEASONS):
            mask = np.ones(len(dev), dtype=bool) if season == "ALL" else dev.season.eq(season).to_numpy()
            finite = mask & ~na & ~nb
            n = int(np.sum(mask & changed))
            nc = int(np.sum(mask & (na != nb)))
            if season == "ALL":
                require(n == expected[c]["changed_rows"] and nc == expected[c]["nan_mask_changed"],
                        f"version diff disagrees with engineering per-feature receipt: {c}")
                if c in FIXED:
                    require(n == 0, f"authority drift: {c}")
            rows.append(dict(feature=c, group=groups.get(c, "other"), season=season, rows=int(mask.sum()),
                             changed_rows=n, nan_mask_changed=nc, new_nan=int((mask & na).sum()),
                             max_abs=float(np.abs(a[finite]-b[finite]).max()) if finite.any() else None))
    require(fifa_changed.sum() == 414, "expected union of 414 changed FIFA keys")
    return rows, fifa_changed


def fifa_activity(fixtures, calendar, loads):
    """独立保守证明：以每季每窗所有队最晚出场，比所有相关比赛的最早截点（不推测缺失队名）。
    如聚合上界不通过，并不证明真实泄漏；阻断待本机逐队核对。零分钟纯征召允许缺戳。
    """
    active = pd.Series(False, index=fixtures.index)
    loads = loads[loads["赛季"].isin(SEASONS)].copy()  # 暴露季不参与检查或选择
    num = loads[["FIFA窗口征召人数", "FIFA窗口出场人数", "FIFA窗口主力出场人数", "FIFA窗口跨洲出场人数",
                 "FIFA窗口国脚累计分钟", "FIFA窗口主力累计分钟"]].apply(pd.to_numeric, errors="raise")
    require(np.isfinite(num.to_numpy()).all() and num.ge(0).all().all(), "invalid FIFA loads")
    raw = loads["最晚国脚出场UTC"].astype("string").str.strip().replace("", pd.NA)
    require(not (raw.isna() & num.iloc[:, 1:].gt(0).any(axis=1)).any(), "appearance without source UTC")
    require(raw.dropna().str.contains(r"(?:Z|[+-]\d\d:?\d\d)$", case=False).all(), "naive FIFA timestamp")
    loads["last"] = pd.to_datetime(raw, utc=True, format="mixed", errors="raise")
    days = calendar.loc[calendar["赛季"].isin(SEASONS), ["赛季", "结束日期"]].drop_duplicates()
    observed = loads.groupby(["赛季", "窗口结束日期"], sort=False)["last"].max()
    require(set(observed.index) <= set(days.itertuples(index=False, name=None)), "undeclared FIFA window")
    for ss, day in days.itertuples(index=False, name=None):
        age = fixtures.kickoff_utc - pd.Timestamp(day, tz="UTC")
        hit = fixtures.season.eq(ss) & age.between(pd.Timedelta(hours=12), pd.Timedelta(days=14))
        if hit.any():
            require((ss, day) in observed, f"FIFA eligible calendar window but no source rows: {ss} {day}")
            last = observed.loc[(ss, day)]
            require(pd.isna(last) or last + pd.Timedelta(minutes=150) <= fixtures.loc[hit, "_decision"].min(),
                    f"FIFA all-team maturity bound inconclusive; check team-level record: {ss} {day}")
            active |= hit
    return fixtures.loc[active, "match_id"].tolist()


def select_windows(covariates):
    """先固定每季密度下/上半区；最接近 P25/P75，平手优先双池覆盖，再按窗 ID。"""
    chosen = []
    for ss in SEASONS[1:]:
        pool = sorted((w for w in covariates if w["season"] == ss), key=lambda w: (w["fixtures"], w["window_id"]))
        require(len(pool) >= 2, f"insufficient windows: {ss}")
        target = np.quantile([w["fixtures"] for w in pool], [.25, .75])
        middle = len(pool)//2
        pairs = [(lo, hi) for lo in pool[:middle] for hi in pool[middle:]
                 if lo["fixtures"] < hi["fixtures"] and lo["fifa_fixtures"] + hi["fifa_fixtures"] > 0]
        require(pairs, f"no valid low/high FIFA-inclusive pair: {ss}")
        lo, hi = min(pairs, key=lambda p: (abs(p[0]["fixtures"]-target[0])+abs(p[1]["fixtures"]-target[1]),
                                            -sum((min(w["card_fixtures"],w["corner_fixtures"])/w["fixtures"]) for w in p),
                                            p[0]["window_id"],p[1]["window_id"]))
        chosen.extend([dict(lo, role="low", target=float(target[0])), dict(hi, role="high", target=float(target[1]))])
    return chosen


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
    try:
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def gate(engineering, root, out):
    meta = json.loads(pinned_text(engineering / MANIFEST, "f46e7645432d809202cbef5ea5b4f994144d4fc8").decode("utf-8-sig"))
    files = meta["files"]
    contract = meta["feature_contract"]
    require(meta["status"] == "COMPLETE" and files["dev_43f_v2"]["sha256"] == NEW_SHA, "wrong V2 identity")
    cfg = base.load_config(ROOT / "configs/research_base_v1.yaml")
    spaces = project_features(cfg["tracks"]["big5_early"]["full_features"])
    for space,n in (("new43F",43),("new37F",37)):
        require(spaces[space] == contract[f"{n}f_ordered"], f"{space} ordered list differs")
    full = spaces["new43F"]
    cols = list(dict.fromkeys(KEY + full + ["season","line","unit","y_unb","opening_covered","kickoff_utc",
                    "label_available_at","cutoff_1900_utc","six_feature_cutoff_utc","is_star","kind","mcat"]))
    dev = asset(root, files["dev_43f_v2"], cols)
    old = asset(root, files["frozen_early_dev"], [c for c in cols if c != "six_feature_cutoff_utc"])
    asset(root, files["early_v2_full"], [])  # 只检签名 & footer，不把压测季载入训练或选窗。
    asset(root, files["frozen_early_full"], [])
    six = asset(root, files["strict_six_source"], KEY + FIFA + COACH + ["six_feature_cutoff_utc"])
    idx = keys(dev)
    require(len(dev) == 250024 and dev.opening_covered.eq(True).all() and set(dev.season) == set(SEASONS),
            "new denominator/season/coverage")
    si = keys(six).get_indexer(idx)
    require((si >= 0).all(), "strict source lacks covered key")
    six = six.iloc[si].reset_index(drop=True)
    dev = dev.reset_index(drop=True)
    for c in FIFA + COACH:
        require((dev[c].eq(six[c]) | (dev[c].isna() & six[c].isna())).all(), f"strict six mismatch: {c}")
    cutoff = utc(dev.cutoff_1900_utc)
    require(cutoff.equals(utc(six.six_feature_cutoff_utc)) and cutoff.equals(utc(dev.six_feature_cutoff_utc)),
            "strict six-source cutoff mismatch")
    del six
    ledger_name = files["128_key_audit_receipt"]["path"]
    ledger = pinned_text(engineering.joinpath(*PureWindowsPath(ledger_name).parts),
                         "54e0030ef2225474dfcc8851a7c6576f7f4eb8fb")
    quarantine = pd.read_csv(io.BytesIO(ledger), encoding="utf-8-sig", dtype={"match_id":np.int64})
    require(len(quarantine) == 128 and not idx.intersection(keys(quarantine)).size, "quarantine identity leak")
    old = old[old.season.isin(SEASONS) & old.opening_covered.eq(True)]
    oi = keys(old).get_indexer(idx)
    require(len(old) == len(dev) and (oi >= 0).all(), "old covered keys differ")
    old = old.iloc[oi].reset_index(drop=True)
    for c in ["unit","y_unb","line","is_star","kind","mcat","season"]:
        require(dev[c].eq(old[c]).all(), f"same-key candidate/label contract differs: {c}")
    for c in ["kickoff_utc","label_available_at","cutoff_1900_utc"]:
        require(utc(dev[c]).equals(utc(old[c])), f"same-key clock drift: {c}")
    diffs, changed = compare(dev, old, full, meta["column_diff"]["per_feature"])
    changed_ids = set(dev.loc[changed,"match_id"])
    del old
    dev = base.prepare(dev,"big5_early",cfg,allow_m008_floor_proxy=True)
    require(utc(dev._decision).equals(utc(dev.cutoff_1900_utc)), "not Early 19:00 as of")
    mask = five_state_geometry(dev)[2]
    code = np.asarray(2*dev.unit + 2,dtype=np.int64)
    require((mask > 0).all() and ((mask & (1 << code)) != 0).all(), "illegal five-state support/observed label")
    schedule = base.windows(dev,cfg,0)
    known = pd.read_csv(RECEIPTS/"p2_all_31_windows_schedule.csv", usecols=["window_id","early_cutoff_utc"])
    require(len(schedule) == len(known) == 31 and [k for k,_,_ in schedule] == list(known.window_id), "31-window drift")
    # 不读取旧 OOF。取各窗原策略 cutoff 和 _ready 的同一向后 36M 上限，短历史不谎称 36 个完整月。
    fixtures = dev[["match_id","season","kickoff_utc","_decision"]].drop_duplicates("match_id")
    fifa_file = root/"output/分析基础/球队FIFA国脚损耗.csv"
    fifa_bytes = fifa_file.read_bytes()
    calendar_bytes = (engineering/"data/reference/FIFA国际比赛日窗口.csv").read_bytes()
    calendar, loads = [pd.read_csv(io.BytesIO(b),encoding="utf-8-sig") for b in (calendar_bytes,fifa_bytes)]
    active = fifa_activity(fixtures,calendar,loads)
    require(changed_ids <= set(active) and set(dev.loc[dev[FIFA].ne(0).any(axis=1),"match_id"]) <= set(active),
            "FIFA changed/nonzero outside eligible calendar window")
    audit = []
    for (w,ti,vi), wanted in zip(schedule,utc(known.early_cutoff_utc)):
        va = dev.loc[vi,["match_id","season","mcat","_decision"]]
        t = min(pd.Timestamp(w.split("_")[1]+"-01",tz="UTC"),va._decision.min())
        require(t == wanted and dev.loc[ti,"_ready"].ge(t-pd.DateOffset(months=36)).all()
                and dev.loc[ti,"_ready"].lt(t).all(), f"{w} fold maturity/calendar drift")
        audit.append(dict(window_id=w,season=va.season.iloc[0],fixtures=int(va.match_id.nunique()),
                          fifa_fixtures=int(va.loc[va.match_id.isin(active),"match_id"].nunique()),
                          card_fixtures=int(va.loc[va.mcat.eq("card"),"match_id"].nunique()),
                          corner_fixtures=int(va.loc[va.mcat.eq("corner"),"match_id"].nunique()),
                          train_rows=len(ti), validation_rows=len(vi), cutoff=t.isoformat(),
                          earliest_mature_training_row=dev.loc[ti,"_ready"].min().isoformat()))
    selected = select_windows([{k:v for k,v in row.items() if k in
                               ("window_id","season","fixtures","fifa_fixtures","card_fixtures","corner_fixtures")}
                               for row in audit])
    diff = pd.DataFrame(diffs).to_csv(index=False).encode("utf-8-sig")
    atomic(out.with_name("e0_early_v2_feature_diff.csv"),diff)
    return dict(schema_version="early_v2_e0_v1", status="PASS", engineering_commit=ENG,
                data_path=str(root.joinpath(*PureWindowsPath(files["dev_43f_v2"]["path"]).parts).resolve()),
                data_sha256=NEW_SHA, feature_spaces=spaces, feature_sha256={k:base.semantic(v) for k,v in spaces.items()},
                selected_windows=sorted(w["window_id"] for w in selected), window_selection=selected, all_windows=audit,
                fifa_active_fixture_ids=sorted(active), fifa_input_sha256=hashlib.sha256(fifa_bytes).hexdigest(),
                calendar_sha256=hashlib.sha256(calendar_bytes).hexdigest(), fifa_changed_rows=int(changed.sum()),
                fifa_maturity_bound_violations=0, conditional_on_local_fifa_snapshot=True,
                feature_diff_sha256=hashlib.sha256(diff).hexdigest(), old_oof_reusable_as_new=False,
                reusable={"calendar_31":True,"same_key_labels":True,"quarantine_128":True},
                legal_mask_zero=0, rows=len(dev), stress_rows=0, fits=0,
                assets={k:files[k]["sha256"] for k in ("dev_43f_v2","early_v2_full","strict_six_source",
                                                        "frozen_early_full","frozen_early_dev")},
                label_maturity="m008_floor_proxy_150m; not proof of first publication",
                selector_scope="retrospective outcome-blind covered fixtures; no OOF, not a prospective schedule archive")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engineering-root",type=Path,required=True)
    p.add_argument("--asset-root",type=Path,default=None)
    p.add_argument("--receipt-dir",type=Path,default=RECEIPTS)
    a = p.parse_args()
    out = a.receipt_dir/"e0_early_v2_gate_receipt.json"
    # 不让过期 PASS 在本轮失败或中断后解锁 E1。不同主会话不得共享运行目录。
    atomic(out, b'\xef\xbb\xbf{"status":"RUNNING"}\n')
    try:
        report = gate(a.engineering_root, a.asset_root or ROOT, out)
    except Exception as exc:
        report = dict(schema_version="early_v2_e0_v1",status="FAIL",error=f"{type(exc).__name__}: {exc}",fits=0)
    atomic(out,(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode("utf-8-sig"))
    print(report["status"], report.get("error",report.get("selected_windows")), out)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
