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
from verification.production_aa_verifier import STAGES, _candidate_id, _index, _timestamp, _value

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
    if not rows or not all(_known(r.get("market")) for r in rows):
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


def capture_stage(path, *, stage, input_snapshot, source_ref, rows, decisions=None):
    """在真实阶段完成时增量留证（结算可以晚到）；返回可直接组装 A/A 的阶段与字节签名。"""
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
        protected = ("scope", "input_snapshot", "source_ref", "candidate_receipt", "identities", "publication")
        if (not _known(revision_reason) or any(old.get(k) != evidence.get(k) for k in protected)
                or any(old["stage_receipts"][s] != evidence["stage_receipts"][s] for s in STAGES[:-1])
                or _timestamp(evidence["checked_at"]) <= _timestamp(old["checked_at"])):
            raise ValueError("invalid settlement-only revision")
        evidence["revision"] = {"supersedes_sha256": sha256(raw).hexdigest(), "reason": revision_reason}
    elif revision_reason is not None:
        raise ValueError("revision requires previous archive")
    return _write_once(dest, evidence)


def _write_once(path, evidence):
    dest = Path(path)
    payload = _bytes(evidence)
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
                raise FileExistsError("immutable archive already contains different evidence") from None
    finally:
        name.unlink(missing_ok=True)
    return sha256(payload).hexdigest()
