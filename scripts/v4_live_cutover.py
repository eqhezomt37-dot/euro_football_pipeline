"""Prepare/check locally; operator-only CAS switch and exact rollback. Never publishes remotely."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile
import re

from verification.live_cutover import recipe, assets, _verified, EARLY_PREFIX, PREFIX

from app.cloud_scheduler import file_lock


def _replace_slot(blob, key, previous, next_value):
    # Replace only the original string token, preserving BOM, line endings, whitespace and neighbouring lane bytes.
    pattern=rb'("' + key.encode("ascii") + rb'"\s*:\s*)' + re.escape(json.dumps(previous).encode("ascii"))
    new,n=re.subn(pattern,lambda m:m[1]+json.dumps(next_value).encode("ascii"),blob)
    if n!=1 or json.loads(new)!=dict(json.loads(blob),**{key:next_value}):
        raise ValueError("ambiguous active pointer")
    return new


def change(pointer, backup, expected, root, rollback=False, backup_sha=None, *, lane="live", release=None):
    pointer, backup = Path(pointer),Path(backup)
    if lane not in ("early","live"):
        raise ValueError("invalid lane")
    key="prod" if lane=="early" else "prod_live"
    v34=f"big5.closing_proxy_{lane}.multi.v34_clean-v3.4.0"
    old = _verified(pointer, expected)
    state = json.loads(old.decode("utf-8-sig"))
    rid = release or recipe()[0]
    if not rid.startswith(EARLY_PREFIX if lane=="early" else PREFIX):
        raise ValueError("release/lane mismatch")
    if rollback:
        original = _verified(backup, backup_sha)
        base = json.loads(original.decode("utf-8-sig"))
        peer="prod" if lane=="live" else "prod_live"
        if state.get(key)!=rid or base.get(key)!=v34 or {k:v for k,v in state.items() if k not in (key,peer)}!={k:v for k,v in base.items() if k not in (key,peer)}:
            raise ValueError("not the matching frozen predecessor; refusing cross-lane changes")
        new = _replace_slot(old,key,rid,v34)
    else:
        if state.get(key) != v34:
            raise ValueError("expected original V3.4 lane pointer")
        assets(root,rid)
        new = _replace_slot(old,key,v34,rid)
        with backup.open("xb") as f:
            f.write(old); f.flush(); os.fsync(f.fileno())
    with tempfile.NamedTemporaryFile(dir=pointer.parent,delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(new);f.flush();os.fsync(f.fileno())
        except BaseException:
            f.close();temp.unlink(missing_ok=True);raise
    try:
        # Preserve original filesystem permissions; caller must run as service owner.
        os.chmod(temp, pointer.stat().st_mode)
        _verified(pointer,expected)
        os.replace(temp,pointer)
        if os.name=="posix":
            fd=os.open(pointer.parent,os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
    finally:
        temp.unlink(missing_ok=True)
    return sha256(new).hexdigest()


def qualified_evidence(path, digest, rid, old):
    doc=json.loads(_verified(path,digest))
    if not (doc.get("schema")=="live_cutover_acceptance_v1" and doc.get("release")==rid
            and doc.get("pointer_before")==old and doc.get("environment")=="isolated_linux_2c2g"
            and all(doc.get(k) is True for k in ("strict_t20_raw","reconciled_prefix","actual_publish_readback",
                                                  "normal_empty_missing","rollback_readback","resource_pass"))
            and (not rid.startswith(EARLY_PREFIX) or all(doc.get(k) is True for k in
                 ("early_43f_sources","early_ledger_continuity","early_addons_unchanged")))
            and isinstance(doc.get("sequence_sha256"),str) and len(doc["sequence_sha256"])==64
            and all(c in "0123456789abcdef" for c in doc["sequence_sha256"])):
        raise ValueError("real isolated cutover evidence is missing or belongs to another release")


def main():
    a=ArgumentParser(description=__doc__);a.add_argument("action",choices=("verify","switch","rollback"))
    a.add_argument("--assets",required=True,type=Path);a.add_argument("--pointer",type=Path)
    a.add_argument("--backup",type=Path);a.add_argument("--expected");a.add_argument("--backup-sha");a.add_argument("--scheduler-lock",type=Path)
    a.add_argument("--preflight",type=Path); a.add_argument("--preflight-sha")
    a.add_argument("--lane",choices=("early","live"),default="live")
    a.add_argument("--manifest-sha",help="Early MANIFEST.json pinned SHA")
    a.add_argument("--rollback-release",help="Explicit current immutable release for rollback")
    args=a.parse_args()
    rid=args.rollback_release if args.action=="rollback" and args.rollback_release else recipe(args.lane,args.manifest_sha)[0]
    if args.action=="verify":
        b=assets(args.assets,rid)
        print(json.dumps(dict(model_release=rid,seeds=5,dual_members=len(b["dual"])-1,card_files=len(b["card"] or {}),
                              ordered_features=len(b["columns"]),f14_sha256=sha256(b["f14"]).hexdigest() if b["f14"] else None,
                              deployment_authorized=False)));return
    if None in (args.pointer,args.backup,args.expected,args.scheduler_lock):
        a.error("explicit pointer, backup, expected SHA and actual scheduler lock required")
    if args.action=="switch":
        if not args.preflight or not args.preflight_sha:
            a.error("switch requires independently reviewed isolated 2C2G --preflight and --preflight-sha")
        qualified_evidence(args.preflight,args.preflight_sha,rid,args.expected)
    with file_lock(args.scheduler_lock) as ok:
        if not ok: raise RuntimeError("scheduler in use; pointer unchanged")
        print(change(args.pointer,args.backup,args.expected,args.assets,args.action=="rollback",args.backup_sha,lane=args.lane,release=rid))


if __name__=="__main__":
    main()
