"""预测前严格来源交接：只接受 independently recorded observations + 台账原件，不从特征反填证据。"""
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sqlite3
import numpy as np
import pandas as pd

from dataprep.clock import fixture_int64
from verification.live_cutover import _time, _verified, validate_wave, PRIOR
from app.v4_raw_wave import _rows, _utc, capture_timing, live_capture_window
from model.features.v2_schedule_reader import _bound_payload, validate_bound_xi
from core.team_lookup import normalize_person_name


def _json(data):
    return json.loads(data)


def _hash(data):
    return sha256(data).hexdigest()


def _id(v):
    return str(int(fixture_int64(int(v) if isinstance(v,str) and v.isdecimal() else v)))


def _key(r):
    return str(r["match_id"])+"/"+r["opportunity_key"]


class OperationalCaptureHold(ValueError):
    """可采集而不可作为严格决策。独立回执不是已打分、已出单或确认空。"""
    def __init__(self, slot, decision, timing, issues, capture_sha):
        self.receipt=dict(status="OPERATIONAL_CAPTURE_HOLD",clock_mode="operational_live",
                          scheduled_at=slot.isoformat(),decision_at=decision.isoformat(),
                          capture_timing=timing,source_issues=issues,capture_sha256=capture_sha)
        super().__init__(f"OPERATIONAL_CAPTURE_HOLD: {decision.isoformat()} is not strict T-20")


def packet_decision(doc, scheduled_at, observed_through, early):
    """签名目录按计划键幂等；签名 decision_at 才是数据冻结时点，不能晚于执行。"""
    slot, decision, limit = map(_time, (scheduled_at, doc.get("decision_at"), observed_through))
    if early:
        if decision != slot or decision > limit:
            raise ValueError("Early frozen cutoff mismatch")
        return decision
    _, late = live_capture_window()
    if not slot <= decision <= min(limit,slot+late):
        raise ValueError("Live signed decision exceeds capture window or execution clock")
    expected_mode = "strict_t20" if decision == slot else "operational_live"
    if (decision != slot or "scheduled_at" in doc) and _time(doc.get("scheduled_at")) != slot:
        raise ValueError("Live signed scheduled T-20 mismatch")
    if doc.get("clock_mode",expected_mode) != expected_mode:
        raise ValueError("late capture cannot be labelled strict T-20")
    return decision


def check_live_quote(quote, at, *, scheduled_at=None):
    # at 是实际冻结时点，绝不读取未来。仅显式提供实际业务计划时允许用晚到原件。
    decision = _time(at)
    slot = decision if scheduled_at is None else _time(scheduled_at)
    early, late = live_capture_window()
    seen = _time(quote["collected_at"])
    if quote.get("kickoff_utc") is not None or slot != decision:
        if _time(quote.get("kickoff_utc"))-pd.Timedelta(minutes=20) != slot:
            raise ValueError("live quote does not belong to scheduled T-20")
    if str(quote.get("source","")).strip().casefold() != "5dollar" or str(quote.get("bookmaker","")).strip().casefold() != "bet365":
        raise ValueError("live quote must be captured 5Dollar/Bet365")
    timing = capture_timing(seen,slot)
    if not slot <= decision <= slot+late or not slot-early <= seen <= decision:
        raise ValueError(f"live quote not fresh in capture window: {timing}")
    return timing


def _require_source(db_path, match, at, *, live=False, scheduled_at=None):
    # 重新读实际收集表，严禁仅信传入 CSV 的手填来源；同一源/赛程/原 payload。
    item=dict(fixture_id=_id(match["fixture_id"]),league=match["league"],home=match["home"],away=match["away"],
              kickoff=_utc(match["kickoff_utc"]))
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri()+"?mode=ro",uri=True,timeout=.3)) as db:
        db.row_factory=sqlite3.Row
        db.execute("BEGIN")  # 两个 SELECT 共用同一 SQLite 只读快照，防止两次读取之间来源漂移。
        quotes=_rows(db,"odds_snapshots",item,at.to_pydatetime())
        lineups=_rows(db,"lineup_snapshots",item,at.to_pydatetime())
    hits=[q for q in quotes if str(q["id"])==str(match.get("snapshot_id"))
          and q["source_fixture_identifier"]==item["fixture_id"]
          and _time(q["collected_at"])==_time(match["odds_collected_at"])
          and _json(q["raw_payload"])==match.get("odds_json")]
    if len(hits)!=1 or not isinstance(match.get("odds_json"),dict):
        raise ValueError("raw source quote unavailable or mismatched at cutoff")
    if live:
        hits[0].update(check_live_quote(hits[0],at,scheduled_at=scheduled_at))
    validate_bound_xi(match,lineups)  # 也查“只有门将/只有 confirmed 标记”的伪确认。
    refs = {normalize_person_name(match[n]) for n in ("referee","ref_name") if str(match.get(n) or "").strip()}
    if refs:
        captured = {normalize_person_name(l.get("referee_name") or "") for l in lineups
                    if l["source"] in ("ESPN","PitchAPI","API-Football") and _bound_payload(match,l) is not None}
        missing = {"","unknown","unk","none","null","na","n a","tbd","未知","待定","无"}
        # 当两份有效同期来源给出不同人名时，不任选其一证明裁判。
        if len(refs)!=1 or refs & missing or refs != captured-missing:
            raise ValueError("referee claimed without matching captured person")
    return dict(quote=hits[0],lineups=lineups)


def _frame(matches, bundle, at, db, ckpt):
    from model.features.v2_prematch import build_v2_prematch_rows
    # 空原件也是已签事实。剔除后再调用 legacy builder，避免其按 snapshot_id 二次读出新赔率。
    matches = [m for m in matches if m.get("odds_json")]
    if not matches:
        return pd.DataFrame()
    early=bundle["cfg"]["selection"]["mode"]=="early_batch"
    cfg=bundle["cfg"]
    opts=dict(db_path=db,ckpt_path=ckpt,as_of_utc=at,track="early" if early else "live",
              include_event_edges=not early,frozen_f14_bytes=bundle["f14"],s_tier_dtype="float64",use_context_cache=False)
    if cfg.get("feature_missing_contract") is not None:
        # The native entry passes the signed generation to the builder and applies its source/NaN masks.
        from model.features.v4_missing_contract import build_online
        f=build_online(matches,verified_model_metadata=cfg,**opts)
    else:
        f=build_v2_prematch_rows(matches,feature_version="v3",kappa_profile="poisson",
                                 strict_early_1900=early,strict_v4_quotes=True,**opts)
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


def produce(capture_root, input_root, at, ids, bundle, db, ckpt, *, observed_through=None):
    """签名源交接 -> 逐场实际原件核对重建 -> 原子 packet。局部异常不伪造空池。"""
    at=_time(at);release=bundle["release"];root=Path(input_root);root.mkdir(parents=True,exist_ok=True)
    stamp=str(at.value);dest=root/stamp; src=Path(capture_root)/stamp
    if dest.exists():
        # 已发布不可改写；调用方接着校验已签名 packet。
        return dest
    source_sha=(src/"capture.ready").read_text(encoding="ascii").strip()
    doc=_json(_verified(src/"capture.json",source_sha))
    wanted={_id(v) for v in ids}
    early = bundle["cfg"]["selection"]["mode"] == "early_batch"
    slot = at
    at = packet_decision(doc,slot,slot if observed_through is None else observed_through,early)
    if not (doc.get("schema")=="v4_cutover_capture_v1" and doc["release"]==release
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
            m=by_id[k];raw[k]=_require_source(db,m,at,live=not early,scheduled_at=slot);good[k]=m
        except (ValueError,KeyError,TypeError,OverflowError,sqlite3.Error,OSError) as exc:
            states[k]="unavailable";issues[k]=type(exc).__name__+": "+str(exc)[:250]
    # 原件可在容错窗内成功入档，但既有打分/策略只接受严格 T-20；不能让晚到变成静默空单。
    if not early and at!=slot:
        if not raw:
            raise ValueError(f"no verified fixture in operational capture: {issues}")
        timing={k:capture_timing(v["quote"]["collected_at"],slot) for k,v in raw.items()}
        raise OperationalCaptureHold(slot,at,timing,issues,source_sha)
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
        if not early:
            out.update(scheduled_at=slot.isoformat(),clock_mode="strict_t20")
        manifest=json.dumps(out,ensure_ascii=False,separators=(",",":")).encode()
        (stage/"packet.json").write_bytes(manifest)
        (stage/"packet.ready").write_text(_hash(manifest),encoding="ascii")
        stage.rename(dest)
    return dest
