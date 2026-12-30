"""预测前严格来源交接：只接受 independently recorded observations + 台账原件，不从特征反填证据。"""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import sqlite3
import numpy as np
import pandas as pd

from dataprep.clock import fixture_int64
from verification.live_cutover import _time, _verified, validate_wave, PRIOR
from app.v4_raw_wave import _rows, _utc


def _json(data):
    return json.loads(data)


def _hash(data):
    return sha256(data).hexdigest()


def _id(v):
    return str(int(fixture_int64(int(v) if isinstance(v,str) and v.isdecimal() else v)))


def _key(r):
    return str(r["match_id"])+"/"+r["opportunity_key"]


LIVE_CAPTURE_TTL = pd.Timedelta(minutes=5)  # V4 cutover only, bound collection age, not provider update age


def check_live_quote(quote, at):
    age = _time(at) - _time(quote["collected_at"])
    if str(quote.get("source","")).strip().casefold() != "5dollar" or str(quote.get("bookmaker","")).strip().casefold() != "bet365":
        raise ValueError("live quote must be captured 5Dollar/Bet365")
    if not pd.Timedelta(0) <= age <= LIVE_CAPTURE_TTL:
        raise ValueError("live quote not freshly collected within five minutes of T-20")


def _require_source(db_path, match, at, *, live=False):
    # 重新读实际收集表，严禁仅信传入 CSV 的手填来源；同一源/赛程/原 payload。
    item=dict(fixture_id=_id(match["fixture_id"]),league=match["league"],home=match["home"],away=match["away"],
              kickoff=_utc(match["kickoff_utc"]))
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri()+"?mode=ro",uri=True,timeout=.3)) as db:
        db.row_factory=sqlite3.Row
        quotes=_rows(db,"odds_snapshots",item,at.to_pydatetime())
        lineups=_rows(db,"lineup_snapshots",item,at.to_pydatetime())
    hits=[q for q in quotes if str(q["id"])==str(match.get("snapshot_id"))
          and q["source_fixture_identifier"]==item["fixture_id"]
          and _time(q["collected_at"])==_time(match["odds_collected_at"])
          and _json(q["raw_payload"])==match.get("odds_json")]
    if len(hits)!=1:
        raise ValueError("raw source quote unavailable or mismatched at cutoff")
    if live:
        check_live_quote(hits[0], at)
    # 阵容/裁判的时间和原件单独保留；未取到阵容允许训练合同的缺失值，不认历史补造。
    if match.get("home_xi") or match.get("away_xi"):
        if not any(all((l.get("xi",{}).get(s,{}) or {}).get("reported_starters")==11 for s in ("home","away")) for l in lineups):
            raise ValueError("lineup claimed but no captured complete source")
    ref=str(match.get("referee") or match.get("ref_name") or "").strip()
    if ref:
        from core.team_lookup import loose_key
        if not any(loose_key(ref)==loose_key(str(l.get("referee_name") or "")) for l in lineups):
            raise ValueError("referee claimed without pre-cutoff source")
    return dict(quote=hits[0],lineups=lineups)


def _frame(matches, bundle, at, db, ckpt):
    from model.features.v2_prematch import build_v2_prematch_rows
    early=bundle["cfg"]["selection"]["mode"]=="early_batch"
    f=build_v2_prematch_rows(matches,db_path=db,ckpt_path=ckpt,as_of_utc=at,track="early" if early else "live",
                            feature_version="v3",kappa_profile="poisson",strict_early_1900=early,include_event_edges=not early,
                            frozen_f14_bytes=bundle["f14"],s_tier_dtype="float64",strict_v4_quotes=True,use_context_cache=False)
    if f.empty:
        return f
    # 只消化实际源 fixture_id；legacy display match_id 不作为强键。
    if not set(f.fixture_id.map(_id))<={_id(m["fixture_id"]) for m in matches}:
        raise ValueError("fixture changed during rebuild")
    f=f.copy();f["match_id"]=f.fixture_id.map(lambda x:int(_id(x))).astype(np.int64)
    f["decision_at"]=at.isoformat()
    f["opportunity_key"]=f.market_key+"|"+f.kind+"|"+f.side_tag+"|"+f.line.astype(str)+"|"+f.is_star.astype(str)
    return f


def _attach_market_priors(frame, proof):
    # 理论五态来自独立同期报价计算回执，不以现有模型预测伪装；值/时点/legal mask 仍须消费端验真。
    if frame.empty:
        return frame
    result=frame.copy()
    for c in PRIOR:
        result[c]=[proof[_key(r)][c]["value"] for r in frame.to_dict("records")]
    return result


def _ledger(folder, doc, at, release):
    def data(name):return _verified(folder/name,doc["files"][name])
    prev,hist=[pd.read_parquet(BytesIO(data(n))) for n in ("day_prefix.parquet","mature_history.parquet")]
    led=_json(data("ledger.json"))
    # 由实际发布和独立成熟记录端交接其回执，而非读取文件 mtime/历史预测倒推出已发单。
    if not (led.get("schema")=="v4_observed_ledger_v1" and led["release"]==release and _time(led["as_of"])==at
            and led.get("prefix_complete") is True and led.get("history_inventory_complete") is True):
        raise ValueError("non-authoritative or incomplete ledger")
    for name in ("published_receipt","maturity_receipt"):
        obj=_json(data(name+".json"))
        if obj.get("release")!=release or obj.get("source_id") in (None,"","UNKNOWN") or _time(obj["as_of"])>at:
            raise ValueError("missing actual independent ledger receipt")
        if obj.get("rows_sha256")!=doc["files"]["day_prefix.parquet" if name=="published_receipt" else "mature_history.parquet"]:
            raise ValueError("ledger source data digest mismatch")
        if name=="published_receipt" and obj.get("issued")!=led["issued"]:
            raise ValueError("issued prefix does not match publisher receipt")
    for f in (prev,hist):
        if not f.empty and (f.match_id.dtype!=np.int64 or not f.model_recipe_id.eq(release).all()
                             or f.decision_at.map(_time).ge(at).any()):
            raise ValueError("invalid previous scorer/time")
    if not hist.empty:
        if not hist.label_available_at.map(_time).lt(at).all() or not hist.label_available_at.map(_time).ge(hist.kickoff_utc.map(_time)+pd.Timedelta(minutes=150)).all():
            raise ValueError("unmatured historical observations")
    return prev,hist,led


def produce(capture_root, input_root, at, ids, bundle, db, ckpt):
    """签名源交接 -> 逐场实际原件核对重建 -> 原子 packet。局部异常不伪造空池。"""
    at=_time(at);release=bundle["release"];root=Path(input_root);root.mkdir(parents=True,exist_ok=True)
    stamp=str(at.value);dest=root/stamp; src=Path(capture_root)/stamp
    if dest.exists():
        # 已发布不可改写；调用方接着校验已签名 packet。
        return dest
    source_sha=(src/"capture.ready").read_text(encoding="ascii").strip()
    doc=_json(_verified(src/"capture.json",source_sha))
    wanted={_id(v) for v in ids}
    if not (doc.get("schema")=="v4_cutover_capture_v1" and doc["release"]==release and _time(doc["decision_at"])==at
            and set(doc["fixtures"])==wanted):
        raise ValueError("independent capture roster/clock/release mismatch")
    def data(name):return _verified(src/name,doc["files"][name])
    prev,hist,led=_ledger(src,doc,at,release)
    matches=_json(data("matches.json")); proof=_json(data("proof.json"))
    by_id={_id(m["fixture_id"]):m for m in matches}
    if set(by_id)!={k for k,v in doc["fixtures"].items() if v=="captured"} or len(by_id)!=len(matches):
        raise ValueError("unreconciled capture inventory")
    if not set(doc["fixtures"].values())<={"captured","confirmed_empty","unavailable"}:
        raise ValueError("unknown raw capture status")
    states={};issues={};rows=[];keep_matches=[];keep_proof={};raw={}; good={}
    for k,state in doc["fixtures"].items():
        if state!="captured":
            # 仅文字状态不能证明实际无机会；真实源已抓取且重建无合法盘口才可确认空。
            states[k]="unavailable"
            issues[k]="no actual captured raw source; never confirmed empty"
            continue
        try:
            m=by_id[k];raw[k]=_require_source(db,m,at,live=bundle["cfg"]["selection"]["mode"]!="early_batch");good[k]=m
        except (ValueError,KeyError,TypeError,OverflowError,sqlite3.Error,OSError) as exc:
            states[k]="unavailable";issues[k]=type(exc).__name__+": "+str(exc)[:250]
    # 正常波只共享一次滚动状态。仅在真实构表错误时拆到单场定位。
    batch=None
    if good:
        try:
            batch=_frame(list(good.values()),bundle,at,db,ckpt)
        except (ValueError,KeyError,TypeError,OverflowError,sqlite3.Error,OSError):
            pass
    for k,m in good.items():
        try:
            frame=_frame([m],bundle,at,db,ckpt) if batch is None else (
                batch.loc[batch.match_id.map(str).eq(k)].copy() if not batch.empty else batch.copy())
            per={key:val for key,val in proof.items() if key.startswith(k+"/")}
            # 明确无效的非正大小合约在构表已剔除，不能因该旧证据使其它有效盘口一起丢弃。
            per={key:val for key,val in per.items() if not (
                val.get("kind",{}).get("value") in ("total","team_total") and
                isinstance(val.get("line",{}).get("value"),(int,float)) and val["line"]["value"]<=0)}
            frame=_attach_market_priors(frame,per)
            validate_wave(frame,per,bundle,at)  # no fit/no forecast yet
            if frame.empty:
                states[k]="confirmed_empty"
            else:
                rows.append(frame);keep_matches.append(m);keep_proof.update(per);states[k]="available"
        except (ValueError,KeyError,TypeError,OverflowError,sqlite3.Error,OSError) as exc:
            states[k]="unavailable";issues[k]=type(exc).__name__+": "+str(exc)[:250]
    if "unavailable" in states.values() and not rows:
        raise ValueError("no verified fixture; do not turn unknown into a published empty batch")
    current=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
    # 发布 packet 时锁定源 receipt 和实际只读原件；数据包与 ready 同一次目录 rename 对外可见。
    with TemporaryDirectory(dir=root,prefix=".packet-") as tmp:
        stage=Path(tmp)/"ready";stage.mkdir()
        for n,f in (("current",current),("day_prefix",prev),("mature_history",hist)):
            f.to_parquet(stage/(n+".parquet"),index=False)
        for n,v in (("matches",keep_matches),("proof",keep_proof),("raw",raw),("ledger",led)):
            (stage/(n+".json")).write_text(json.dumps(v,ensure_ascii=False,default=str,allow_nan=False),encoding="utf-8")
        files={f.name:_hash(f.read_bytes()) for f in stage.iterdir()}
        out=dict(schema="cutover_wave_v1",release=release,decision_at=at.isoformat(),prior_day_prefix_complete=True,
                 history_inventory_complete=True,quote_pool="ALL20_LEGAL",fixtures=states,issues=issues,
                 issued=led["issued"],f14_sha256=bundle["cfg"]["f14_sha256"],capture_sha256=source_sha,files=files)
        manifest=json.dumps(out,ensure_ascii=False,separators=(",",":")).encode()
        (stage/"packet.json").write_bytes(manifest)
        (stage/"packet.ready").write_text(_hash(manifest),encoding="ascii")
        stage.rename(dest)
    return dest
