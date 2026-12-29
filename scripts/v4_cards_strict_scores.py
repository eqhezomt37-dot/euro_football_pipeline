"""按身份验入独立逐行来源，只在可证明的同一截止时刻复算；拒绝以 float64 强转冒充 F14。"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from scripts import v4_cards_076_evidence as a
from scripts import v4_cards_stress_head as h
from verification.v4_inference_bundle import validate_feature_schema

KEY=a.KEY
def utc(x): return pd.to_datetime(x,utc=True,format="mixed",errors="raise").astype("datetime64[ns, UTC]")


def maturity(frame):
    required=["actual_end_at","first_available_at","revision_available_at"]
    for c in required:
        if c not in frame or frame[c].isna().any():raise ValueError("缺独立成熟/版本时刻 "+c)
    a.check(frame["maturity_source_id"].notna().all() and frame["maturity_source_id"].astype(str).str.strip().ne("").all(),"缺成熟回执来源")
    end,first,revision=[utc(frame[c]) for c in required]
    ko=utc(frame.kickoff_utc)
    a.check(end.gt(ko).all() and first.ge(end).all() and revision.ge(first).all(),"成熟事件顺序不符")
    return pd.concat([ko+pd.Timedelta(minutes=150),end,first,revision],axis=1).max(axis=1)


def verified_rows(frame,evidence,cols):
    """证据来自独立授权的原始归档，绝不能从 frame 复制；按强键映射后的稳定行号和列绑定。"""
    e=evidence.copy(); a.check(not e.duplicated(["row_no","feature"]).any(),"证据重复")
    e=e.set_index(["row_no","feature"])
    idx=pd.MultiIndex.from_product([frame.index,cols],names=["row_no","feature"])
    a.check(e.index.symmetric_difference(idx).empty,"禁止只验非空值或部分54列")
    e=e.reindex(idx); raw=e["value"].to_numpy(dtype=np.float64)
    a.check(e.source_id.notna().all() and e.source_id.astype(str).str.strip().ne("").all(),"缺独立来源")
    available=utc(e.available_at).array.asi8
    a.check(e.available_at.notna().all() and np.all(available<=np.repeat(utc(frame.decision_at).array.asi8,len(cols))),"特征缺时刻/晚于截点")
    a.check(not np.isinf(raw).any() and np.array_equal(frame[cols].to_numpy(dtype=np.float64).ravel(),raw,equal_nan=True),"与独立时点观测值不符")


def strict_scores(path, digest, raw, card_dir, static):
    from model.features.v32_new_features import compute_event_edge_features
    from scripts import v4_cards_stress_2627 as m
    p=Path(path);a.check(a.sha(p)==digest,"独立归档签名不符")
    config=json.loads(p.read_bytes())
    a.check(config.get("role")=="read_only_stress" and config.get("raw_sha256")==m.RAW_SHA
         and config.get("source_kind")=="independent_timestamped_archive" and config.get("model_asset_id")==h.MODEL_ID
         and config.get("recipe")=="unchanged_dev_contract" and config.get("calibration_fits")==0,
         "缺独立赛前来源/冻结身份")
    def load(name):
        file=p.parent/name
        a.check(file.resolve().parent==p.parent.resolve() and a.sha(file)==config["sha256"][name],"来源文件改动："+name)
        return pd.read_parquet(file)
    q=load("quotes.parquet")
    a.check(q.match_id.dtype==np.int64 and not q.duplicated(KEY).any(),"独立报价表重复键")
    rz=raw.loc[raw.season.eq(m.EXP)].set_index(KEY,verify_integrity=True)
    q=q.set_index(KEY,verify_integrity=True)
    a.check(q.index.symmetric_difference(rz.index).empty,"未逐行解释608场原始宇宙")
    q=q.reindex(rz.index)
    cutoff=utc(rz.kickoff_utc)-pd.Timedelta(minutes=20)
    a.check(q.eligible.dtype==bool and utc(q.decision_at).eq(cutoff).all(),"独立时钟或资格缺失")
    a.check(q.loc[~q.eligible,"exclusion_reason"].notna().all()
            and q.loc[~q.eligible,"exclusion_reason"].astype(str).str.strip().ne("").all(),"未分类排除行")
    ok=q.loc[q.eligible]
    a.check(not ok.empty and ok.snapshot_id.notna().all() and ok.snapshot_id.astype(str).str.strip().ne("").all()
            and ok.quote_source_id.notna().all() and ok.quote_source_id.astype(str).str.strip().ne("").all() and utc(ok.quote_time).le(cutoff.loc[ok.index]).all(),"缺严格报价快照或报价晚到")
    # row_no 绑定此固定输入、强键及价格；遇缺证票允许有原因地排除，不能静默缩小压力季分母。
    a.check(q.row_no.is_unique and np.array_equal(q.row_no.to_numpy(),np.arange(len(rz),dtype=np.int64)), "row_no 不对应原始冻结强键顺序")
    import pyarrow.parquet as pq
    keep=[c for c in pq.read_schema(m.RAW).names if c not in {"unit","outcome","label_available_at"} and not c.startswith(("shift_","y_"))]
    base=pd.read_parquet(m.RAW,columns=keep,filters=[("season","==",m.EXP)])
    a.check(pd.MultiIndex.from_frame(base[KEY]).equals(rz.index),"原始行次序变化")
    f=base.iloc[ok.row_no.to_numpy()].copy().reset_index(drop=True)
    a.check(np.array_equal(f.hk_odds.to_numpy(),ok.hk_odds.to_numpy()) and np.isfinite(f.hk_odds).all()
        and f.hk_odds.gt(0).all(),"独立报价水位不符")
    # 预测侧不携带任何比赛结果；历史状态只由带真实成熟回执的前序事实更新。
    f.index=ok.row_no.to_numpy(dtype=np.int64)
    f["decision_at"]=utc(ok.decision_at).to_numpy(); f["_decision"]=f["decision_at"]
    f["kickoff_utc"]=utc(f.kickoff_utc); f["snapshot_id"]=ok.snapshot_id.to_numpy()
    f["quote_timestamp"]=utc(ok.quote_time).to_numpy(); f["source_bookmaker"]=ok.bookmaker.to_numpy()
    a.check(ok.bookmaker.notna().all() and ok.bookmaker.astype(str).str.strip().ne("").all(),"缺同钟庄家")
    f["quote_bookmaker"]=f.source_bookmaker;f["market"]=f.market_key;f["side"]=f.side_tag
    # 不采信未证明的显式反侧或仅同赛场的 pair_id；按本快照实测价格配对。
    f["quote_timing"]="T-20";f.drop(columns=["pair_id"],errors="ignore",inplace=True)
    f["opp_hk_odds"]=np.nan
    if "opp_hk_odds" in ok:
        has=ok.opp_hk_odds.notna()
        if has.any():
            other=ok.loc[has]
            a.check(other.opp_quote_source_id.notna().all() and other.opp_quote_source_id.astype(str).str.strip().ne("").all()
                and utc(other.opp_quote_time).le(cutoff.loc[other.index]).all(),"反侧价缺独立时点来源")
            f.loc[has.to_numpy(),"opp_hk_odds"]=other.opp_hk_odds.to_numpy()
    proof=load("features.parquet")
    cols=[x[0] for x in static["model"]["feature_schema"]]
    f14=static["verified_bytes"]["feature_generators"]["F14"]
    a.check(hashlib.sha256(f14).hexdigest()==config["frozen_f14_sha256"],"F14 身份变化")
    dates=dict(zip(f.match_id,utc(f.decision_at)))
    a.check(f.groupby("match_id").decision_at.nunique().eq(1).all(),"比赛被拆成多时钟")
    edges=compute_event_edge_features(f.reset_index(drop=True),db_path=m.R/"data/europe_football.sqlite3",
        as_of_utc=dates,frozen_f14_bytes=f14,s_tier_dtype="float64")
    a.check(len(edges)==len(f) and all(edges.dtypes=="float64"),"非冻结 F14 float64 输出")
    for c in edges:f[c]=edges[c].to_numpy()
    validate_feature_schema(static["model"]["feature_schema"],f[cols])
    verified_rows(f,proof,cols)
    enrich=h.b4.enrich(h.b4.contract_quotes(f),"B04_B_5state_init_score")
    a.check(enrich.index.equals(f.index),"先验错行")
    # 公共输入的合法五态；只有牌使用另一头，球/角逐元素不变。
    probs=h.predict_dual(enrich,cols,static);mask=h.b4.geometry(enrich)[2]; f["legal_mask"]=mask
    iscard=f.mcat.eq("card"); pcard=probs.copy()
    have_card=(card_dir/"manifest.json").is_file()
    if have_card:
        a.check(a.sha(card_dir/"manifest.json")==config.get("card_asset_sha256"),"冻结牌头身份未经独立验收")
        prior,booster=h.load_card(card_dir,cols)
        pcard[iscard]=h.predict_card(enrich.loc[iscard],cols,prior,booster)
    legal=(mask[:,None]&(1<<np.arange(5)))!=0
    for v in (probs,pcard):
        a.check(np.isfinite(v).all() and (v>=0).all() and (v[~legal]==0).all() and np.allclose(v.sum(1),1,atol=1e-12,rtol=0),"五态非法")
    a.check(np.array_equal(probs[~iscard],pcard[~iscard]),"球/角不得改动")
    f[a.D]=probs@a.UNIT
    if have_card:f[a.X]=pcard@a.UNIT
    # 此后才接回已结算标签；原始标签须与独立版本一致。还原成熟时点防止+150代理冒充事实。
    z=ok.reset_index().copy();z["kickoff_utc"]=f.kickoff_utc.to_numpy();mt=maturity(z)
    labels=pd.read_parquet(m.RAW,columns=KEY+["unit"],filters=[("season","==",m.EXP)]).set_index(KEY,verify_integrity=True)
    order=pd.MultiIndex.from_frame(f[KEY]);f["unit"]=labels.loc[order,"unit"].to_numpy()
    a.check(np.array_equal(f.unit.to_numpy(),ok.settled_unit.to_numpy()) and f.unit.isin(a.UNIT).all(),"结算版本/盘口结果不符")
    f["label_available_at"]=mt.to_numpy()
    return m.prepare(f),load("dev_maturity.parquet")
