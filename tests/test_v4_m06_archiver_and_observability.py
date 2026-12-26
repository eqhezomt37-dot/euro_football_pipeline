"""纯合成 M0.06 数据；归档不选单，A/A 必须来自独立来源。"""
from codecs import BOM_UTF8
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from app.release.drift_monitor import evaluate_three_ledgers
from verification.m06_candidate_archiver import (
    archive_wave as finalize, candidate_roster_sha256, capture_stage, market_direction_concentration, read_stage,
)
from verification.production_aa_verifier import STAGES, verify_production_aa

BIG = np.int64(2**53 + 1)
SNAP = "fixture-feed/14"
DECISION = "2026-05-12T11:00:00+00:00"


def wave():
    k = [{"fixture_id": BIG, "key": side} for side in ("a", "b", "c", "d")]
    pay = {"raw_probability": .7, "raw_score": .76, "referee_id": np.int64(65), "referee_version": "r1",
           "line": 2.25, "water": .90, "line_source": "book-A", "price_source": "derived_star", "line_at": DECISION, "price_at": DECISION}
    cand = [{**row, "payload": {**pay, "market": "cards" if i < 2 else "corners",
                                 "direction": "home" if i == 0 else "away", "is_card": i < 2}}
            for i, row in enumerate(k)]
    ranks = [{**r, "rank": i + 1, "score": .73-i/10, "zpen": -.03} for i, r in enumerate(k[:3])]
    pick = {"key": "ticket-a", "members": [k[0]], "payload": {"unit": 1}}
    settle = {"key": "ticket-a", "period": "regulation_90", "mature": True,
              "last_kickoff_at": "2026-05-12T12:00:00+00:00", "ready_at": "2026-05-12T15:30:00+00:00",
              "result": {"state": "HW", "pure": .5, "water": .45}}
    stages = {s: {"complete": True, "input_snapshot": SNAP, "source_ref": "collector/" + s, "rows": rows}
              for s, rows in zip(STAGES, (cand, k[:3], ranks, [pick], [settle]))}
    stages["eligible"]["decisions"] = [{**r, "eligible": i != 3, "reject_reason": "stale price" if i == 3 else None}
                                      for i, r in enumerate(k)]
    return {"scope": {"product": "big5_early", "clock": "early_1900",
                      "sales_day": "2026-05-12", "decision_at": DECISION}, "source_ref": "capture/13",
            "checked_at": "2026-05-12T16:00:00+00:00", "input_snapshot": SNAP, "stages": stages,
            "candidate_receipt": {"source_ref": "collector/candidates", "input_snapshot": SNAP,
                                  "keys_sha256": candidate_roster_sha256(k), "count": len(k)},
            "identities": {f"{kind}_sha256": str(i)*64
                           for i, kind in enumerate(("model", "config", "feature", "strategy"), 1)},
            "publication": {"status": "verified_remote", "release_id": "release-A", "payload_sha256": "a"*64,
                            "remote_selected_keys": ["ticket-a"], "remote_sha256": "a"*64, "remote_ref": "server/release-A"}}


def read(p):
    assert p.read_bytes().startswith(BOM_UTF8)
    return json.loads(p.read_text(encoding="utf-8-sig"))


def archive_wave(path, snap, **kwargs):
    """模拟五个独立采集点；传给封账器的不是事后用选单生成的母集。"""
    src = deepcopy(snap)
    for name, s in src["stages"].items():
        if "capture_sha256" not in s:
            with TemporaryDirectory(dir=path.parent) as folder:
                f = Path(folder) / (name + ".json")
                sha = capture_stage(f, stage=name, **{k: s[k] for k in ("rows", "source_ref", "input_snapshot", "decisions") if k in s})
                src["stages"][name] = read_stage(f, sha256_expected=sha, stage=name, input_snapshot=s["input_snapshot"])
    return finalize(path, src, **kwargs)


def test_immutable_incremental_stage_and_weekend_aa(tmp_path):
    source = wave()
    original = deepcopy(source)
    online, replay = deepcopy(source), deepcopy(source)
    replay["source_ref"] = "offline/replay"
    for side, snap in (("prod", online), ("replay", replay)):
        for s, stage in snap["stages"].items():
            f = tmp_path / side / (s + ".json")
            digest = capture_stage(f, stage=s, input_snapshot=SNAP, source_ref=stage["source_ref"], rows=stage["rows"],
                                   decisions=stage.get("decisions"))
            assert digest == sha256(f.read_bytes()).hexdigest()
            snap["stages"][s] = read_stage(f, sha256_expected=digest, stage=s, input_snapshot=SNAP)
        out = tmp_path / (side + ".json")
        assert archive_wave(out, snap) == archive_wave(out, snap) == sha256(out.read_bytes()).hexdigest()
    p, r = read(tmp_path/"prod.json"), read(tmp_path/"replay.json")
    diff = verify_production_aa(p, r)
    assert diff["status"] == "PASS" and diff["counts"]["production"] == dict(zip(STAGES, (4, 3, 3, 1, 1)))
    assert p["stages"]["candidates"]["rows"][0]["fixture_id"] == 2**53 + 1
    assert source == original
    obs = p["observability"]
    assert obs["unknown_field_counts"] == {"referee_role": 4}
    assert obs["pools"]["candidates"]["market_share"] == {"cards": .5, "corners": .5}
    assert obs["pools"]["candidates"]["market_direction_hhi"] == .375
    assert obs["pools"]["eligible"]["market_share"]["cards"] == 2/3
    assert obs["pools"]["selected"]["market_direction_hhi"] == 1
    alt = obs["same_fixture_alternatives"][0]
    assert [x["key"] for x in alt["best_card"]] == ["b"]
    assert [x["key"] for x in alt["best_noncard"]] == ["c"]
    assert p["stages"]["eligible"]["decisions"][-1]["reject_reason"] == "stale price"
    assert p["stages"]["ranking"]["rows"][0]["zpen"] == -.03


@pytest.mark.parametrize("stage", STAGES)
def test_missing_stage_is_blocked_even_if_picks_exist(stage, tmp_path):
    snap = wave()
    del snap["stages"][stage]
    with pytest.raises(ValueError, match="BLOCKED"):
        archive_wave(tmp_path/"missing.json", snap)
    assert not (tmp_path/"missing.json").exists()


@pytest.mark.parametrize("case", ("no_receipt", "roster", "scope", "reason", "eligible", "clock",
                                  "remote", "remote_roster", "int64", "late_settlement", "identity"))
def test_fails_closed(case, tmp_path):
    src = wave()
    c = src["stages"]["candidates"]["rows"]
    if case == "no_receipt":
        del src["candidate_receipt"]
    if case == "roster":
        c.pop()
    if case == "scope":
        src["stages"]["ranking"]["input_snapshot"] = "foreign"
    if case == "reason":
        del src["stages"]["eligible"]["decisions"][-1]["reject_reason"]
    if case == "eligible":
        src["stages"]["eligible"]["decisions"][0]["eligible"] = False
    if case == "clock":
        c[0]["payload"]["price_at"] = "2026-05-12T11:00:01Z"
    if case == "remote":
        src["publication"]["remote_sha256"] = "b"*64
    if case == "remote_roster":
        src["publication"]["remote_selected_keys"] = ["ticket-other"]
    if case == "int64":
        c[0]["payload"]["referee_id"] = 2**63
    if case == "late_settlement":
        src["stages"]["settlement"]["rows"][0]["ready_at"] = "2026-05-12T16:01:00Z"
    if case == "identity":
        src["identities"].pop("config_sha256")
    with pytest.raises(ValueError):
        archive_wave(tmp_path/"invalid.json", src)
    assert not (tmp_path/"invalid.json").exists()


def test_explicit_empty_no_action_not_a_passing_aa(tmp_path):
    src = wave()
    for stage in src["stages"].values():
        stage["rows"] = []
    src["stages"]["eligible"]["decisions"] = []
    src["candidate_receipt"].update(count=0, keys_sha256=candidate_roster_sha256([]))
    src["publication"] = {"status": "NOT_PUBLISHED"}
    with pytest.raises(ValueError, match="no_action"):
        archive_wave(tmp_path/"empty.json", src)
    src["no_action_reason"] = "schedule feed complete; no games"
    archive_wave(tmp_path/"empty.json", src)
    out = read(tmp_path/"empty.json")
    assert out["capture_status"] == "NO_ACTION"
    assert out["observability"]["pools"]["selected"]["market_hhi"] is None
    assert verify_production_aa(out, {**out, "source_ref": "replay"})["status"] == "BLOCKED"


def test_immutable_revision_and_byte_receipt(tmp_path):
    src = wave()
    v1, v2 = tmp_path/"1.json", tmp_path/"2.json"
    digest = archive_wave(v1, src)
    src["checked_at"] = "2026-05-12T19:00:00Z"
    src["stages"]["settlement"]["rows"][0]["result"] = {"state": "P", "pure": 0, "water": 0}
    with pytest.raises(FileExistsError):
        archive_wave(v1, src)
    archive_wave(v2, src, previous=v1, revision_reason="official regulation-time correction")
    assert read(v2)["revision"]["supersedes_sha256"] == digest == sha256(v1.read_bytes()).hexdigest()
    assert read(v1)["stages"]["settlement"]["rows"][0]["result"]["state"] == "HW"
    src["stages"]["ranking"]["rows"][0]["score"] = 0.2
    with pytest.raises(ValueError, match="settlement-only"):
        archive_wave(tmp_path/"fake.json", src, previous=v1, revision_reason="rewrite rank")
    with pytest.raises(ValueError, match="bytes"):
        read_stage(v2, sha256_expected=digest, stage="ranking", input_snapshot=SNAP)


def test_unknown_observability_never_changes_picks(tmp_path):
    src = wave()
    before = deepcopy(src["stages"]["selected"])
    p = src["stages"]["candidates"]["rows"][1]["payload"]
    for name in ("direction", "referee_id", "referee_version", "price_source", "is_card"):
        del p[name]
    archive_wave(tmp_path/"x.json", src)
    out = read(tmp_path/"x.json")
    assert out["stages"]["selected"]["rows"] == before["rows"]
    assert out["observability"]["evidence_status"] == "UNKNOWN"
    assert out["stages"]["candidates"]["rows"][1]["payload"]["referee_id"] == "UNKNOWN"
    diag = out["observability"]["pools"]["candidates"]
    assert diag["status"] == "UNKNOWN" and diag["market_direction_hhi"] is None and diag["market_hhi"] == .5
    assert out["observability"]["same_fixture_alternatives"][0]["best_card"] == "UNKNOWN"


def test_drift_observability_read_only_and_unknown():
    metrics = dict(lane="big5_live", supply_ratio=1., missing_key_rate_delta=0., raw_mad_ratio=1.,
                   pass_rate_ratio=1., delta_tail_uplift=0., delta_rank_ic=0., market_skew_ratio=1.,
                   cusum_residuals=[0.])
    rows = [{"market": "cards", "direction": "away"}]*4
    base = evaluate_three_ledgers(**metrics)
    observed = evaluate_three_ledgers(**metrics, market_pools={"selected": rows})
    assert (base.factor_flags, base.action, base.shadow_scale_lambda) == (
        observed.factor_flags, observed.action, observed.shadow_scale_lambda)
    diag = observed.diagnostics["market_concentration"]
    assert diag["selected"]["market_direction_hhi"] == 1 and diag["eligible"]["status"] == "UNKNOWN"
    assert market_direction_concentration(None)["count"] is None
    for v in (None, np.nan):
        missing = evaluate_three_ledgers(**{**metrics, "supply_ratio": v})
        assert missing.factor_flags == ("UNKNOWN",) and missing.cusum_pos_max is None
    assert evaluate_three_ledgers(**{**metrics, "cusum_residuals": []}).factor_flags == ("UNKNOWN",)


def test_unsigned_or_changed_stage_blocks_sealing(tmp_path):
    s = wave()
    with pytest.raises(ValueError, match="stage receipt"):
        finalize(tmp_path/"unsigned.json", s)
    row = s["stages"]["candidates"]
    p = tmp_path / "candidate-stage.json"
    digest = capture_stage(p, stage="candidates", rows=row["rows"], source_ref=row["source_ref"], input_snapshot=SNAP)
    s["stages"]["candidates"] = read_stage(p, sha256_expected=digest, stage="candidates", input_snapshot=SNAP)
    s["stages"]["candidates"]["rows"][0]["payload"]["raw_score"] = .123
    with pytest.raises(ValueError, match="candidates bytes"):
        archive_wave(tmp_path/"changed.json", s)


def test_aa_detects_changed_rejection_without_altering_raw_candidates(tmp_path):
    original, replay = wave(), wave()
    replay["source_ref"] = "independent/replay"
    replay["stages"]["eligible"]["decisions"][-1]["reject_reason"] = "different reason"
    for i, src in enumerate((original, replay)):
        archive_wave(tmp_path/f"{i}.json", src)
    a, b = (read(tmp_path/f"{i}.json") for i in range(2))
    assert a["stage_receipts"]["candidates"] == b["stage_receipts"]["candidates"]
    assert a["stage_receipts"]["eligible"] != b["stage_receipts"]["eligible"]
    diff = verify_production_aa(a, b)
    assert diff["status"] == "DIFF"
    assert [(x["stage"], x["field"]) for x in diff["differences"]] == [("candidates", "archived_eligibility")]


def _stream_wave(tmp_path, *, run_id="scheduler/early:14", stages=STAGES):
    from verification import m06_candidate_archiver as arch
    src = wave()
    root, spool = tmp_path / "archive", tmp_path / "recovery"
    def append(event, payload):
        return arch.append_archive_event(root, spool, run_id=run_id, input_snapshot=SNAP,
                                         event=event, payload=payload)
    header = {k: src[k] for k in ("scope", "identities", "candidate_receipt", "source_ref")}
    assert append("header", header)["storage"] == "ARCHIVED"
    for name in stages:
        assert append(name, src["stages"][name])["storage"] == "ARCHIVED"
    return src, root, spool, append


def test_pending_before_publication_or_maturity_then_seal_same_run(tmp_path):
    from verification import m06_candidate_archiver as arch
    src, root, _, append = _stream_wave(tmp_path, stages=STAGES[:-1])
    seal = lambda: arch.seal_archive_run(root, run_id="scheduler/early:14", checked_at=src["checked_at"])
    result = seal()
    assert result["status"] == "ARCHIVE_PENDING" and set(result["missing"]) == {"publication", "settlement"}
    assert result["observation_status"] == "UNKNOWN" and not list(root.rglob("sealed.json"))
    first = append("candidates", src["stages"]["candidates"])
    assert first == append("candidates", src["stages"]["candidates"])
    assert append("publication", src["publication"])["storage"] == "ARCHIVED"
    assert seal()["missing"] == ["settlement"]
    assert append("settlement", src["stages"]["settlement"])["storage"] == "ARCHIVED"
    sealed = seal()
    assert sealed["status"] == "CAPTURED" and sealed == seal()
    actual = read(Path(sealed["path"]))
    assert actual["run_id"] == "scheduler/early:14"
    assert actual["stages"]["candidates"]["rows"][0]["fixture_id"] == 2**53 + 1
    src["source_ref"] = "independent/replay"
    archive_wave(tmp_path/"replay.json", src)
    assert verify_production_aa(actual, read(tmp_path/"replay.json"))["status"] == "PASS"


@pytest.mark.parametrize("err", [PermissionError(13, "read only"), OSError(28, "no space")])
def test_sidecar_spool_prepared_bytes_replay_once(tmp_path, monkeypatch, err):
    from verification import m06_candidate_archiver as arch
    src, root, spool, append = _stream_wave(tmp_path, stages=())
    writer = arch._write_once
    def refuse(path, evidence):
        if Path(path).is_relative_to(root):
            raise err
        return writer(path, evidence)
    with monkeypatch.context() as m:
        m.setattr(arch, "_write_once", refuse)
        a = append("candidates", src["stages"]["candidates"])
        assert a["status"] == "ARCHIVE_PENDING" and a["storage"] == "SPOOLED"
        assert append("candidates", src["stages"]["candidates"])["sha256"] == a["sha256"]
        pending, = (spool/"pending").glob("*.json")
        assert read(pending)["reason"] == "ARCHIVE_WRITE_FAILED"
        still, = arch.replay_archive_spool(root, spool)
        assert still["storage"] == "SPOOLED" and pending.is_file()
    # 进程重启后无需旧内存；先写成、来不及删暂存也能安全重放。
    assert append("candidates", src["stages"]["candidates"])["storage"] == "ARCHIVED"
    done, = arch.replay_archive_spool(root, spool)
    assert done["storage"] == "ARCHIVED" and done["sha256"] == a["sha256"]
    assert not pending.exists() and arch.replay_archive_spool(root, spool) == []


def test_spool_tampering_and_total_storage_failure_never_pass(tmp_path, monkeypatch):
    from verification import m06_candidate_archiver as arch
    src, root, spool, append = _stream_wave(tmp_path, stages=())
    writer = arch._write_once
    with monkeypatch.context() as m:
        def no_primary(path, evidence):
            if Path(path).is_relative_to(root):
                raise OSError(28, "disk full")
            return writer(path, evidence)
        m.setattr(arch, "_write_once", no_primary)
        append("candidates", src["stages"]["candidates"])
        m.setattr(arch, "_write_once", lambda *args: (_ for _ in ()).throw(OSError(28, "full")))
        fail = append("ranking", src["stages"]["ranking"])
        assert fail["status"] == "ARCHIVE_FAILED" and fail["storage"] == "UNSTORED"
        assert fail["recovery_event"]["event"] == "ranking"
    pending, = (spool/"pending").glob("*.json")
    pack = read(pending)
    pack["record"]["run_id"] = "substitution"
    pending.write_bytes(arch._bytes(pack))
    bad, = arch.replay_archive_spool(root, spool)
    assert bad["status"] == "ARCHIVE_FAILED" and pending.exists()


def test_conflicting_stage_or_snapshot_never_overwrites(tmp_path):
    from verification import m06_candidate_archiver as arch
    src, root, spool, append = _stream_wave(tmp_path, stages=("candidates",))
    before = {p: p.read_bytes() for p in root.rglob("*.json")}
    changed = deepcopy(src["stages"]["candidates"])
    changed["rows"][0]["payload"]["raw_probability"] = .99
    rejected = append("candidates", changed)
    assert rejected["storage"] == "REJECTED" and rejected["status"] == "ARCHIVE_FAILED"
    mismatched = arch.append_archive_event(root, spool, run_id="scheduler/early:14", input_snapshot="other",
                 event="publication", payload=src["publication"])
    assert mismatched["storage"] == "REJECTED"
    assert {p: p.read_bytes() for p in root.rglob("*.json")} == before


def test_pending_or_invalid_proof_cannot_reserve_completed_slot(tmp_path):
    from verification import m06_candidate_archiver as arch
    src, root, _, append = _stream_wave(tmp_path, stages=STAGES[:-1])
    pending = append("publication", {"status": "prepared"})
    assert pending["status"] == "ARCHIVE_PENDING" and pending["storage"] == "ARCHIVED"
    assert append("publication", {**src["publication"], "remote_sha256": "b"*64})["storage"] == "REJECTED"
    immature = deepcopy(src["stages"]["settlement"])
    immature["rows"][0]["mature"] = False
    assert append("settlement", immature)["status"] == "ARCHIVE_PENDING"
    unsealed = arch.seal_archive_run(root, run_id="scheduler/early:14", checked_at=src["checked_at"])
    assert set(unsealed["missing"]) == {"publication", "settlement"}
    assert len(list(root.glob("*/observations/*.json"))) == 2
    assert append("settlement", src["stages"]["settlement"])["storage"] == "ARCHIVED"
    assert append("publication", src["publication"])["storage"] == "ARCHIVED"
    first = arch.seal_archive_run(root, run_id="scheduler/early:14", checked_at=src["checked_at"])
    assert first["status"] == "CAPTURED"
    assert arch.seal_archive_run(root, run_id="scheduler/early:14", checked_at="2026-05-13T21:00:00Z") == first


def test_malformed_observations_rejected_without_crashing_core(tmp_path):
    from verification import m06_candidate_archiver as arch
    src, _, _, append = _stream_wave(tmp_path, stages=())
    h = {k: src[k] for k in ("scope", "identities", "candidate_receipt", "source_ref")}
    for bad in ({**h, "scope": None}, {**h, "candidate_receipt": "bad"}, {**h, "identities": []}):
        assert append("header", bad)["status"] == "ARCHIVE_FAILED"


def test_incomplete_pool_is_unknown_not_normal_or_subset_hhi():
    rows = [{"market": "cards", "direction": "under"}, None]
    report = market_direction_concentration(rows)
    assert report["status"] == "UNKNOWN" and report["market_hhi"] is None
    assert rows == [{"market": "cards", "direction": "under"}, None]
