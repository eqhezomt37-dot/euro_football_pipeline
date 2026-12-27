"""隔离签发与回滚；所有模型/指针/回执均在临时目录，不执行训练或发布。"""
from hashlib import sha256
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from app.release.lane_pointers import LanePointerStore
from products.policy import select_v4_online
from test_v4_candidate_bundle_versioning import build, load

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "research/experiments/EXP-V4-DECISION-CONTRACT/receipts/run_a4_three_layer_aa.py"
spec = importlib.util.spec_from_file_location("a4_isolated_signer", SCRIPT)
a4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a4)


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def releases(tmp_path, monkeypatch):
    old = tmp_path / "archive"
    old.mkdir()
    old_ref = build(old, "live")[1]
    source = old / "live"
    manifest = (source / "model.json").read_bytes()
    (source / "model_manifest.json").write_bytes(manifest)
    monkeypatch.setattr(a4, "TRACK_F", source)
    monkeypatch.setattr(a4, "POLICY_PATH", ROOT / "products/policy.py")
    monkeypatch.setattr(a4, "MODEL_ID", sha256(manifest).hexdigest())
    before = snapshot(old)
    dest = a4.version_directory(tmp_path / "isolated", a4.DEFAULT_RELEASE_TAG)
    refs = a4.freeze_releases(dest, a4.DEFAULT_RELEASE_TAG)
    yield old, old_ref, dest, refs
    assert snapshot(old) == before


@pytest.mark.parametrize("filename", ["recipe.json", "release.json", "a4_three_layer_aa_summary.json"])
def test_equal_bytes_idempotent_and_any_changed_byte_refused(tmp_path, filename):
    p = tmp_path / filename
    original = b'{"recipe":{"sha256":"a"}}'
    h = a4.write_new(p, original)
    mtime = p.stat().st_mtime_ns
    assert a4.write_new(p, original) == h == sha256(original).hexdigest()
    for diff in (original + b" ", original.replace(b'"a"', b'"b"')):
        with pytest.raises(FileExistsError):
            a4.write_new(p, diff)
    assert p.read_bytes() == original and p.stat().st_mtime_ns == mtime


@pytest.mark.parametrize("tag", ["../escape", "/absolute", "v3_contract", "."])
def test_tag_cannot_reuse_old_or_escape(tmp_path, tag):
    with pytest.raises(ValueError):
        a4.version_directory(tmp_path, tag)


def test_versioned_releases_cold_load_without_refreshing_archive(releases, monkeypatch, tmp_path):
    old, old_ref, dest, refs = releases
    old_loaded = load(old, old_ref, "live")
    snapshot_new = snapshot(dest)
    assert a4.freeze_releases(dest, a4.DEFAULT_RELEASE_TAG) == refs
    for key, cap in (("P11", 3), ("P19", 5)):
        ref = refs[key]
        path = dest / ref["release_path"]
        assert sha256(path.read_bytes()).hexdigest() == ref["release_sha256"]
        # 用真实 W1 加载器读独立的新目录；旧发行仍按原先 selector 字节验签。
        loaded = load(dest, {"path": path.name, "sha256": ref["release_sha256"]},
                      "live", selector_bytes=(dest / "selector.py").read_bytes())
        assert loaded["release_id"] != old_loaded["release_id"]
        assert loaded["model_asset_id"] == old_loaded["model_asset_id"]
        assert loaded["verified_bytes"] == old_loaded["verified_bytes"]
        assert loaded["strategy"]["cap"] == cap
        assert tuple(loaded["strategy"]["tie_break"]) == (
            ("ev_unit", "desc"), ("match_id", "asc"), ("opportunity_key", "asc"))
    assert load(old, old_ref, "live") == old_loaded
    new_selector = tmp_path / "changed_policy.py"
    new_selector.write_bytes((dest / "selector.py").read_bytes() + b"\n")
    monkeypatch.setattr(a4, "POLICY_PATH", new_selector)
    with pytest.raises(FileExistsError):
        a4.freeze_releases(dest, a4.DEFAULT_RELEASE_TAG)
    assert snapshot(dest) == snapshot_new


def test_release_cas_rolls_both_directions_without_mutating_either_version(releases, tmp_path):
    old, old_ref, dest, refs = releases
    old_sha = old_ref["sha256"]
    new_sha = refs["P19"]["release_sha256"]
    before = snapshot(dest)
    store = LanePointerStore(tmp_path / "private")
    lane = "big5_live"
    for rev, (digest, status) in enumerate(((old_sha, "EMPTY"), (new_sha, "READY"))):
        store.commit_lane(lane, release_id=digest, status=status, expected_rev=rev,
                          artifact_sha256=digest, payload={"release_sha256": digest})
    original_records = snapshot(store.releases_dir)
    for rev, digest, status in ((2, old_sha, "EMPTY"), (3, new_sha, "READY")):
        prior = store.targets_path.read_bytes()
        with pytest.raises(ValueError, match="代次冲突"):
            store.rollback_lane(lane, target_release_id=digest, expected_rev=rev - 1)
        assert store.targets_path.read_bytes() == prior
        restored = store.rollback_lane(lane, target_release_id=digest, expected_rev=rev)
        assert (restored["active_release_id"], restored["artifact_sha256"], restored["status"],
                restored["rev"]) == (digest, digest, status, rev + 1)
    assert snapshot(store.releases_dir) == original_records and snapshot(dest) == before


def test_signed_tie_break_same_score_market_side_distinct_lines(releases):
    _, _, dest, refs = releases
    r = refs["P19"]
    with pytest.raises(ValueError, match="mismatched bytes"):
        a4.load_release(dest / r["release_path"], release_sha="0" * 64, cap=5,
                        strategy_sha=r["implementation_sha256"])
    loaded, kwargs = a4.load_release(dest / r["release_path"], release_sha=r["release_sha256"], cap=5,
                                     strategy_sha=r["implementation_sha256"])
    rows = pd.DataFrame({"match_id": pd.Series([2**53 + 1] * 2, dtype="int64"),
                         "opportunity_key": ["total|over|2.75", "total|over|2.25"],
                         "market_key": "total", "side_tag": "over", "line": [2.75, 2.25],
                         "ev_unit": .12, "hk_odds": .8, "kickoff_utc": pd.Timestamp("2025-05-01T16:00Z")})
    assert loaded["strategy"]["tie_break"][-1] == ("opportunity_key", "asc")
    for order in ([0, 1], [1, 0]):
        picks, _ = select_v4_online(rows.iloc[order], **kwargs)
        assert picks[["match_id", "opportunity_key"]].values.tolist() == [[2**53 + 1, "total|over|2.25"]]
