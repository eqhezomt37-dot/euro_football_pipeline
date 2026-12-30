"""M0.06 离线只写一次的波次归档。调用方提供各阶段实际观测；不连接生产、选单或倒推母集。

输入沿用 production_aa_verifier 的信封。每层须携带 source_ref、input_snapshot；
candidate_receipt 是上游在资格过滤前冻结的清册；不能用下游选单生成它。修订只追加。
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from dataprep.clock import fixture_int64
from verification.production_aa_verifier import STAGES, _candidate_id, _index, _scope, _timestamp, _value

UNKNOWN = "UNKNOWN"
_FIELDS = ("raw_probability", "raw_score", "market", "direction", "is_card", "referee_id",
           "referee_version", "referee_role", "line", "water", "line_source", "line_at", "price_source", "price_at")


def _bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8-sig")


def candidate_roster_sha256(rows):
    """采集端在原始机会读完时冻结签名：Int64 + 来源系统完整机会键，与输入行序无关。"""
    return sha256(_bytes(sorted(_candidate_id(row) for row in rows))).hexdigest()


def _known(value):
    return isinstance(value, str) and bool(value.strip()) and value.strip() == value and value != UNKNOWN


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def market_direction_concentration(rows):
    """按机会行（非去重场次）算份额；有缺口不从可见子集推全量 HHI；无分母也不报 0。"""
    rows = None if rows is None else list(rows)
    result = {"status": UNKNOWN, "count": None if rows is None else len(rows),
              "market_share": None, "market_direction_share": None, "market_hhi": None, "market_direction_hhi": None}
    if not rows or not all(isinstance(r, dict) and _known(r.get("market")) for r in rows):
        return result
    n = len(rows)
    markets = {k: c / n for k, c in sorted(Counter(r["market"] for r in rows).items())}
    result.update(market_share=markets, market_hhi=math.fsum(p*p for p in markets.values()))
    if all(_known(r.get("direction")) for r in rows):
        counts = Counter((r["market"], r["direction"]) for r in rows)
        shares = [{"market": m, "direction": d, "count": c, "share": c/n} for (m, d), c in sorted(counts.items())]
        result.update(status="OBSERVED", market_direction_share=shares,
                      market_direction_hhi=math.fsum(x["share"]**2 for x in shares))
    return result


def _explicit_ids(value):
    if isinstance(value, list):
        for row in value:
            _explicit_ids(row)
    elif isinstance(value, dict):
        for k, v in value.items():
            if k in {"match_id", "fixture_id", "referee_id"} and v not in (None, UNKNOWN):
                value[k] = int(fixture_int64(v))  # JSON 整数无 32 位/浮点中转
            else:
                _explicit_ids(v)


def _observations(evidence, indexed):
    cand = {k: r["payload"] for k, r in indexed["candidates"].items()}
    elig, ranked = indexed["eligible"], indexed["ranking"]
    selected = {_candidate_id(m) for r in indexed["selected"].values() for m in r["members"]}
    # 母集在资格过滤前已冻结；所有通过/拒绝和理由属于资格阶段，不反写原始候选。
    decisions = evidence["stages"]["eligible"].get("decisions")
    if not isinstance(decisions, list):
        raise ValueError("missing all-candidate eligibility decisions")
    by_key = {_candidate_id(d): d for d in decisions}
    if len(by_key) != len(decisions) or by_key.keys() != cand.keys():
        raise ValueError("eligibility decision roster must exactly cover candidates")
    unknown = Counter()
    for key, p in cand.items():
        decision = by_key[key]
        if type(decision.get("eligible")) is not bool or decision["eligible"] != (key in elig):
            raise ValueError("eligibility decision missing or disagrees with eligible roster")
        if not decision["eligible"] and not _known(decision.get("reject_reason")):
            raise ValueError("rejected opportunity without reject_reason")
        # 缺少观测不假定默认为 0；原始分数和策略调整必须由对应阶段提供。
        for name in _FIELDS:
            if p.get(name, UNKNOWN) == UNKNOWN:
                unknown[name] += 1
        for name in ("line_at", "price_at"):
            if p[name] != UNKNOWN and _timestamp(p[name]) > _timestamp(evidence["scope"]["decision_at"]):
                raise ValueError(f"{name} after decision")
        if key in ranked and ranked[key].get("zpen", UNKNOWN) == UNKNOWN:
            unknown["zpen"] += 1
    pools = {name: market_direction_concentration(cand[k] for k in keys)
             for name, keys in (("candidates", cand), ("eligible", elig), ("selected", sorted(selected)))}

    def best(keys, card):
        keys = list(keys)
        typed = [k for k in keys if cand[k]["is_card"] is card]
        unknown_ranks = [ranked[k]["rank"] for k in keys if type(cand[k]["is_card"]) is not bool]
        best_rank = min((ranked[k]["rank"] for k in typed), default=math.inf)
        if unknown_ranks and min(unknown_ranks) <= best_rank:
            return UNKNOWN
        # 保留同名次的全部真实替代，不另造 tie-break。
        return [{"fixture_id": k[0], "key": k[1], "rank": best_rank, "score": ranked[k]["score"]}
                for k in sorted(typed) if ranked[k]["rank"] == best_rank]

    other = sorted(set(elig) - selected)
    by_fixture = defaultdict(list)
    for k in other:
        by_fixture[k[0]].append(k)
    alternatives = [{"selected_member": {"fixture_id": k[0], "key": k[1]},
                     **{name: best(by_fixture[k[0]], card)
                        for name, card in (("best_card", True), ("best_noncard", False))}}
                    for k in sorted(selected)]
    return {"evidence_status": UNKNOWN if unknown else "OBSERVED", "unknown_field_counts": dict(unknown),
            "denominator": "distinct_fixture_opportunity_keys", "pools": pools, "same_fixture_alternatives": alternatives,
            "wave_alternatives": {"best_card": best(other, True), "best_noncard": best(other, False)}}


def _stage_record(*, stage, input_snapshot, source_ref, rows, decisions=None):
    if stage not in STAGES or not all(_known(v) for v in (input_snapshot, source_ref)) or not isinstance(rows, (list, tuple)):
        raise ValueError("explicit stage/source/rows required")
    record = _value({"stage": stage, "complete": True, "input_snapshot": input_snapshot,
                     "source_ref": source_ref, "rows": rows})
    if stage == "eligible":
        if not isinstance(decisions, (list, tuple)):
            raise ValueError("eligible stage requires all-candidate decisions")
        record["decisions"] = _value(decisions)
    elif decisions is not None:
        raise ValueError("eligibility decisions belong to eligible stage")
    _explicit_ids(record)
    # 这里只规范缺测表示，不修改原始打分；UNIT 等无概率目标由调用方显式传 NOT_APPLICABLE。
    for row in record["rows"]:
        if stage == "candidates":
            for name in _FIELDS:
                if row["payload"].get(name) is None:
                    row["payload"][name] = UNKNOWN
        elif stage == "ranking" and row.get("zpen") is None:
            row["zpen"] = UNKNOWN
    return record


def capture_stage(path, *, stage, input_snapshot, source_ref, rows, decisions=None):
    """在真实阶段完成时增量留证（结算可以晚到）；返回可直接组装 A/A 的阶段与字节签名。"""
    record = _stage_record(stage=stage, input_snapshot=input_snapshot, source_ref=source_ref, rows=rows,
                           decisions=decisions)
    return _write_once(path, record)


def read_stage(path, *, sha256_expected, stage, input_snapshot):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != sha256_expected:
        raise ValueError("stage bytes disagree with capture receipt")
    record = json.loads(raw.decode("utf-8-sig"))
    if record.get("stage") != stage or record.get("input_snapshot") != input_snapshot:
        raise ValueError("stage identity mismatch")
    return {**record, "capture_sha256": sha256_expected}


def archive_wave(path, source, *, previous=None, revision_reason=None):
    """stages 仅接收 read_stage 验签的五层观测。五阶段封账后保存；同一目标同字节可重试、异字节拒写。previous 仅允许成熟结算修订。"""
    dest = Path(path)
    evidence = _value(source)  # 深复制，拒收非 JSON/非有限数，不污染原选择
    _explicit_ids(evidence)
    missing = []
    indexed, _, snap, _ = _index(evidence, "archive", missing)
    empty_note = "archive.candidates: no observed opportunities"
    if any(reason != empty_note for reason in missing):
        raise ValueError("BLOCKED: " + "; ".join(missing))
    for stage in STAGES:
        observed = evidence["stages"][stage]
        signed = {k: v for k, v in observed.items() if k != "capture_sha256"}
        if sha256(_bytes(signed)).hexdigest() != observed.get("capture_sha256"):
            raise ValueError(f"BLOCKED: {stage} bytes disagree with stage receipt")
        if (observed.get("stage") != stage or observed.get("input_snapshot") != snap
                or not _known(observed.get("source_ref"))):
            raise ValueError(f"{stage}: missing source or mismatched input_snapshot")
    candidates = evidence["stages"]["candidates"]
    receipt = evidence.get("candidate_receipt", {})
    if not (_known(receipt.get("source_ref")) and receipt["source_ref"] == candidates["source_ref"]
            and candidates["source_ref"] != evidence["stages"]["selected"]["source_ref"]
            and receipt.get("input_snapshot") == snap and type(receipt.get("count")) is int
            and receipt["count"] == len(candidates["rows"])
            and receipt.get("keys_sha256") == candidate_roster_sha256(candidates["rows"])):
        raise ValueError("BLOCKED: original candidate receipt mismatch")
    picked = bool(indexed["selected"])
    if not picked and not _known(evidence.get("no_action_reason")):
        raise ValueError("no_action evidence required")
    if not all(_sha(evidence.get("identities", {}).get(n)) for n in
               ("model_sha256", "feature_sha256", "config_sha256", "strategy_sha256")):
        raise ValueError("missing frozen identities")
    pub = evidence.get("publication", {})
    if picked or pub.get("status") != "NOT_PUBLISHED":
        # 读回摘要必须点名本批全部选单（票/期键，不是腿键）；不能拿同日同数量的另一批来验。
        if (not isinstance(pub.get("remote_selected_keys"), list)
                or sorted(pub["remote_selected_keys"]) != sorted(k[0] for k in indexed["selected"])):
            raise ValueError("BLOCKED: remote selected roster differs")
        if not (pub.get("status") == "verified_remote" and _known(pub.get("release_id"))
                and _sha(pub.get("payload_sha256"))
                and pub.get("remote_sha256") == pub["payload_sha256"] and _known(pub.get("remote_ref"))):
            raise ValueError("BLOCKED: publication/readback evidence missing or mismatched")
    evidence["observability"] = _observations(evidence, indexed)
    # 五层原件已在采集端封存。这里为 A/A 作精确键投影：其原生 eligible 层只含通过者，
    # 因此拒因要附在候选行才会被现有 verifier 逐字段比较，不拿末级选单倒推。
    decisions = {_candidate_id(d): d for d in evidence["stages"]["eligible"]["decisions"]}
    for row in candidates["rows"]:
        if "archived_eligibility" in row:
            raise ValueError("reserved archived_eligibility field")
        d = decisions[_candidate_id(row)]
        row["archived_eligibility"] = {k: v for k, v in d.items() if k not in {"key", "fixture_id"}}
    evidence["stage_receipts"] = {s: evidence["stages"][s].pop("capture_sha256") for s in STAGES}
    evidence["capture_status"] = "CAPTURED" if picked else "NO_ACTION"
    evidence["revision"] = None
    if previous is not None:
        raw = Path(previous).read_bytes()
        old = json.loads(raw.decode("utf-8-sig"))
        protected = ("run_id", "scope", "input_snapshot", "source_ref", "candidate_receipt", "identities", "publication")
        if (not _known(revision_reason) or any(old.get(k) != evidence.get(k) for k in protected)
                or any(old["stage_receipts"][s] != evidence["stage_receipts"][s] for s in STAGES[:-1])
                or _timestamp(evidence["checked_at"]) <= _timestamp(old["checked_at"])):
            raise ValueError("invalid settlement-only revision")
        evidence["revision"] = {"supersedes_sha256": sha256(raw).hexdigest(), "reason": revision_reason}
    elif revision_reason is not None:
        raise ValueError("revision requires previous archive")
    return _write_once(dest, evidence)


class _ArchiveConflictError(FileExistsError):
    """目标不可变归档文件已存在且内容字节不一致（区别于 Windows mkdir 的普通 FileExistsError）。"""


def _write_once(path, evidence):
    dest = Path(path)
    payload = _bytes(evidence)
    created_dirs = []
    folder = dest.parent
    while not folder.exists() and folder != folder.parent:
        created_dirs.append(folder)
        folder = folder.parent
    dest.parent.mkdir(parents=True, exist_ok=True)
    # 同盘临时文件 + 原子不覆盖的硬链接。读者不会看到半个文件或被替换的历史。
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(name, dest)
        except FileExistsError:
            if dest.read_bytes() != payload:
                raise _ArchiveConflictError("immutable archive already contains different evidence") from None
        # Linux 断电语义：落盘文件内容还不够，还要持久化新链接及新建目录的目录项。
        if os.name == "posix":
            for folder in (dest.parent, *(d.parent for d in created_dirs)):
                fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
    finally:
        name.unlink(missing_ok=True)
    return sha256(payload).hexdigest()


_EVENTS = ("header", *STAGES, "publication")


def _run_dir(root, run_id):
    if not _known(run_id):
        raise ValueError("explicit authoritative run_id required")
    # 调度器 ID 可含冒号和斜杠，只用于身份，不直接作为文件路径。
    return Path(root) / sha256(run_id.encode("utf-8")).hexdigest()


def _persist_event(root, record):
    folder = _run_dir(root, record["run_id"])
    if record["event"] == "raw_inputs":
        # Separate from mandatory legacy A/A stages: no counterfeit header, no seal waits.
        digest = sha256(_bytes(record)).hexdigest()
        _write_once(folder/"raw_inputs"/(digest+".json"), {"sha256":digest, "record":record})
        return digest
    identity = {k: record[k] for k in ("run_id", "input_snapshot")}
    _write_once(folder / "identity.json", identity)
    digest = sha256(_bytes(record)).hexdigest()
    event, data = record["event"], record["payload"]
    provisional = (event == "publication" and data.get("status") in ("prepared", "UNKNOWN", "NOT_YET_PUBLISHED")
                   or event in STAGES and data.get("complete") is False)
    path = folder/"observations"/(event + "." + digest + ".json") if provisional else folder/(event+".json")
    _write_once(path, {"sha256": digest, "record": record})
    return digest


def append_archive_event(root, spool, *, run_id, input_snapshot, event, payload):
    """旁路采集；调用者必须记录失败回执。缺发布或成熟结果时，不占用对应的完成槽。"""
    base = {"run_id": run_id, "event": event, "status": "ARCHIVE_FAILED", "storage": "REJECTED"}
    try:
        _run_dir(root, run_id)
        if event not in (*_EVENTS, "raw_inputs") or not _known(input_snapshot) or not isinstance(payload, dict):
            raise ValueError("invalid archive event identity")
        data = _value(payload)
        if event in STAGES:
            complete = data.get("complete")
            if (type(complete) is not bool or data.get("input_snapshot") != input_snapshot
                    or data.get("stage", event) != event):
                raise ValueError("require explicit stage completeness and matching input snapshot")
            data = _stage_record(stage=event, input_snapshot=input_snapshot, source_ref=data["source_ref"],
                                 rows=data["rows"], decisions=data.get("decisions"))
            if event == "settlement" and any(r.get("mature") is False for r in data["rows"]):
                complete = False
            data["complete"] = complete
        elif event == "raw_inputs":
            if data.get("schema") != "live_raw_inputs_v1" or not isinstance(data.get("fixtures"), list):
                raise ValueError("invalid raw snapshot payload")
        elif event == "header":
            required = {"scope", "source_ref", "identities", "candidate_receipt"}
            if not required <= data.keys() <= required | {"no_action_reason"}:
                raise ValueError("incomplete or unexpected frozen header")
            _scope(data)
            if not (_known(data["source_ref"]) and isinstance(data["identities"], dict)
                    and all(_sha(data["identities"].get(k + "_sha256")) for k in ("model", "feature", "config", "strategy"))):
                raise ValueError("invalid frozen identities")
            if not isinstance(data["candidate_receipt"], dict) or data["candidate_receipt"].get("input_snapshot") != input_snapshot:
                raise ValueError("candidate receipt snapshot mismatch")
        elif data.get("status") not in ("NOT_PUBLISHED", "prepared", "UNKNOWN", "NOT_YET_PUBLISHED") and not (
                data.get("status") == "verified_remote" and _sha(data.get("remote_sha256"))
                and data["remote_sha256"] == data.get("payload_sha256") and _known(data.get("release_id"))
                and _known(data.get("remote_ref")) and isinstance(data.get("remote_selected_keys"), list)):
            raise ValueError("pending or invalid publication is not remote evidence")
        _explicit_ids(data)
        record = {"run_id": run_id, "input_snapshot": input_snapshot, "event": event, "payload": data}
        digest = sha256(_bytes(record)).hexdigest()
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        return {**base, "reason": str(exc)}
    receipt = {**base, "sha256": digest, "status": "ARCHIVE_PENDING", "observation_status": UNKNOWN}
    try:
        _persist_event(root, record)
        return {**receipt, "storage": "ARCHIVED"}
    except _ArchiveConflictError as exc:
        return {**receipt, "status": "ARCHIVE_FAILED", "storage": "REJECTED", "reason": str(exc)}
    except OSError as exc:
        failure = str(exc)
    # spool 应由运维放在独立可写卷；主盘失败不阻断正常发布，也不假冒已落正式档。
    try:
        _write_once(Path(spool)/"pending"/(digest + ".json"),
                    {"reason": "ARCHIVE_WRITE_FAILED", "record": record})
    except OSError as exc:
        return {**receipt, "status": "ARCHIVE_FAILED", "storage": "UNSTORED",
                "reason": failure, "spool_error": str(exc), "recovery_event": record}
    return {**receipt, "storage": "SPOOLED", "reason": failure}


def replay_archive_spool(root, spool):
    """逐条校验待补录原件。主档已存在且同字节也算补录成功；异字节或损坏保留待人工核对。"""
    results = []
    pending = Path(spool) / "pending"
    try:
        files = sorted(p for p in pending.iterdir() if p.suffix == ".json")
    except FileNotFoundError:
        return []
    except OSError as exc:
        return [{"status": "ARCHIVE_FAILED", "storage": "UNKNOWN", "reason": str(exc)}]
    for path in files:
        result = {"sha256": path.stem, "status": "ARCHIVE_FAILED", "storage": "REJECTED"}
        try:
            raw = path.read_bytes()
            pack = json.loads(raw.decode("utf-8-sig"))
            record = pack["record"]
            if (_bytes(pack) != raw or pack.get("reason") != "ARCHIVE_WRITE_FAILED"
                    or sha256(_bytes(record)).hexdigest() != path.stem
                    or record["event"] not in (*_EVENTS, "raw_inputs") or not _known(record["input_snapshot"])):
                raise ValueError("pending event identity/bytes mismatch")
            result.update(run_id=record["run_id"], event=record["event"])
            _persist_event(root, record)
            path.unlink(missing_ok=True)
            result.update(status="ARCHIVE_PENDING", storage="ARCHIVED")
        except (ValueError, KeyError, TypeError, _ArchiveConflictError) as exc:
            result["reason"] = str(exc)
        except OSError as exc:
            result.update(status="ARCHIVE_PENDING", storage="SPOOLED", reason=str(exc))
        results.append(result)
    return results


def seal_archive_run(root, *, run_id, checked_at):
    """独立补录/封账任务；不得在核心发布前等待本函数成功。历史结果修订沿用 archive_wave(previous=...)。"""
    folder = _run_dir(root, run_id)
    missing, observed, snapshots = [], {}, set()
    try:
        for event in _EVENTS:
            try:
                raw = (folder/(event+".json")).read_bytes()
                pack = json.loads(raw.decode("utf-8-sig"))
            except FileNotFoundError:
                missing.append(event)
                continue
            record = pack["record"]
            if (_bytes(pack) != raw or record["run_id"] != run_id or record["event"] != event
                    or sha256(_bytes(record)).hexdigest() != pack["sha256"]):
                raise ValueError("archive event identity/bytes mismatch")
            snapshots.add(record["input_snapshot"])
            observed[event] = record["payload"]
        if len(snapshots) > 1:
            raise ValueError("cross-snapshot archive")
        if missing:
            return {"run_id": run_id, "status": "ARCHIVE_PENDING", "observation_status": UNKNOWN, "missing": missing}
        snap, = snapshots
        binding = json.loads((folder/"identity.json").read_bytes().decode("utf-8-sig"))
        if binding != {"run_id": run_id, "input_snapshot": snap}:
            raise ValueError("archive run identity mismatch")
        # 稍后的幂等重试不能仅因调用时间推进而产生第二个封账版本。
        path = folder/"sealed.json"
        try:
            checked_at = json.loads(path.read_bytes().decode("utf-8-sig"))["checked_at"]
        except FileNotFoundError:
            pass
        stages = {s: {**observed[s], "capture_sha256": sha256(_bytes(observed[s])).hexdigest()} for s in STAGES}
        source = {**observed["header"], "run_id": run_id, "checked_at": checked_at, "input_snapshot": snap,
                  "stages": stages, "publication": observed["publication"]}
        digest = archive_wave(path, source)
        return {"run_id": run_id, "status": "CAPTURED" if stages["selected"]["rows"] else "NO_ACTION",
                "path": str(path), "sha256": digest}
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        return {"run_id": run_id, "status": "ARCHIVE_FAILED", "observation_status": UNKNOWN, "reason": str(exc)}
