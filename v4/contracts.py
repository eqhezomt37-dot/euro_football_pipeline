"""Pure contracts: strict config, point-in-time rules and content identities."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import re

VIEWS = frozenset(("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c"))
FAMILIES = frozenset(("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls"))
DEV = ("2023-24", "2024-25", "2025-26")
REFERENCE = "2026-27"
TRACKS = frozenset(("early", "live_j1"))


def digest_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_json(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _parse_json(raw: bytes) -> dict:
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k}")
            out[k] = v
        return out
    def reject_constant(value):
        raise ValueError(f"non-finite JSON number: {value}")
    result = json.loads(raw.decode("utf-8-sig"),
                        object_pairs_hook=unique, parse_constant=reject_constant)
    if not isinstance(result, dict):
        raise ValueError("JSON root must be an object")
    return result


def read_json(path: Path) -> dict:
    return _parse_json(path.read_bytes())


def read_frozen_active(path: Path, expected_sha: str) -> tuple[dict, str]:
    """同一份字节快照解析与验签；语义身份跨平台，原始字节身份用于回执。"""
    raw = path.read_bytes()
    active = _parse_json(raw)
    if digest_json(active) != expected_sha:
        raise ValueError("active configuration differs from the frozen baseline; never silently rebase")
    return active, sha256(raw).hexdigest()


@dataclass(frozen=True)
class Arm:
    id: str
    views: tuple[str, ...] | None
    families: tuple[str, ...] | None


def _subset(value, allowed, name):
    if value is None:
        return None
    if (not isinstance(value, list) or not value
            or any(not isinstance(x, str) or x not in allowed for x in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"invalid {name}: {value}")
    return tuple(value)


def _family_weights(value):
    """Validate optional track family weights; downstream replay normalizes positive weights."""
    if value is None:
        return None
    if (not isinstance(value, dict) or not value
            or any(not isinstance(key, str) or key not in FAMILIES for key in value)):
        raise ValueError(f"invalid family_weights: {value}")
    weights = {}
    for key, weight in value.items():
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight <= 0):
            raise ValueError(f"invalid family_weights: {value}")
        weights[key] = float(weight)
    return weights


def validate_plan(plan: dict) -> tuple[Arm, ...]:
    if plan.get("schema") != 2 or plan.get("mode") != "screen_only":
        raise ValueError("only schema 2 offline screen plans are supported")
    if tuple(plan.get("dev_seasons", ())) != DEV or plan.get("reference_season") != REFERENCE:
        raise ValueError("this frozen baseline protocol has fixed seasons")
    if plan.get("expected_windows") != 36:
        raise ValueError("frozen V3.4 baseline requires 36 windows")
    active_sha = plan.get("active_semantic_sha256")
    if ("active_sha256" in plan or not isinstance(active_sha, str)
            or not re.fullmatch(r"[0-9a-f]{64}", active_sha)):
        raise ValueError("active semantic SHA256 is required; raw SHA256 is not a plan identity")
    if not re.fullmatch(r"[0-9a-f]{40}", plan.get("base_commit", "")):
        raise ValueError("base commit SHA is required")
    if set(plan.get("anchors", {})) != {"early", "live_j1"}:
        raise ValueError("both frozen anchors are required")
    tracks = plan.get("tracks", {})
    if tracks and set(tracks) != TRACKS:
        raise ValueError("track family weights must declare early and live_j1 together")
    for track, config in tracks.items():
        if not isinstance(config, dict) or set(config) - {"family_weights"}:
            raise ValueError(f"unsupported {track} track fields")
        _family_weights(config.get("family_weights"))
    arms = []
    for row in plan["arms"]:
        if set(row) != {"id", "views", "families"}:
            raise ValueError("unsupported arm fields")
        ident = row["id"]
        if not isinstance(ident, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", ident):
            raise ValueError("invalid arm id")
        arms.append(Arm(ident, _subset(row["views"], VIEWS, "views"),
                        _subset(row["families"], FAMILIES, "families")))
    if not arms or arms[0] != Arm("champion", None, None):
        raise ValueError("first arm must be the unchanged champion")
    if len(arms) > 12 or len({a.id for a in arms}) != len(arms):
        raise ValueError("duplicate arm or screen budget exceeded")
    return tuple(arms)


def assert_asof(*, available_at: datetime, decision_at: datetime, kickoff_at: datetime) -> None:
    """For new pre-match snapshots; legacy OOF without proof remains unverified."""
    if any(t.tzinfo is None or t.utcoffset() is None
           for t in (available_at, decision_at, kickoff_at)):
        raise ValueError("all timestamps must be timezone aware")
    if not available_at <= decision_at < kickoff_at:
        raise ValueError("point-in-time violation")


def assert_anchor(actual: dict, expected: dict) -> None:
    required = {"picks", "unbeaten_rate", "pure_unit", "pure_unit_dd"}
    if set(expected) != required:
        raise ValueError("incomplete baseline anchor")
    for key in required:
        if actual.get(key) != expected[key]:
            raise ValueError(f"baseline A/A failed: {key}: {actual.get(key)} != {expected[key]}")
