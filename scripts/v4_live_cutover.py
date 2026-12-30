"""Prepare/check locally; operator-only CAS switch and exact rollback. Never publishes remotely."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile

from verification.live_cutover import recipe, assets, _verified

from app.cloud_scheduler import file_lock


def change(pointer, backup, expected, root, rollback=False, backup_sha=None):
    # Operator pauses timer and shares the scheduler lock (see runbook). No sole implicit production path.
    pointer, backup = Path(pointer),Path(backup)
    old = _verified(pointer, expected)
    state = json.loads(old.decode("utf-8-sig"))
    rid = recipe()[0]
    if rollback:
        original = _verified(backup, backup_sha)
        base = json.loads(original.decode("utf-8-sig"))
        test = dict(base, prod_live=rid)
        if state != test or not isinstance(base.get("prod_live"),str) or base["prod_live"].startswith("v4."):
            raise ValueError("not the matching frozen predecessor; refusing cross-lane changes")
        new = original
    else:
        if state.get("prod_live") != "big5.closing_proxy_live.multi.v34_clean-v3.4.0":
            raise ValueError("expected original V3.4 Live pointer")
        assets(root,rid)
        with backup.open("xb") as f:
            f.write(old); f.flush(); os.fsync(f.fileno())
        new = (json.dumps(dict(state,prod_live=rid),ensure_ascii=False,indent=2)+"\n").encode()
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
            and isinstance(doc.get("sequence_sha256"),str) and len(doc["sequence_sha256"])==64
            and all(c in "0123456789abcdef" for c in doc["sequence_sha256"])):
        raise ValueError("real isolated cutover evidence is missing or belongs to another release")


def main():
    a=ArgumentParser(description=__doc__);a.add_argument("action",choices=("verify","switch","rollback"))
    a.add_argument("--assets",required=True,type=Path);a.add_argument("--pointer",type=Path)
    a.add_argument("--backup",type=Path);a.add_argument("--expected");a.add_argument("--backup-sha");a.add_argument("--scheduler-lock",type=Path)
    a.add_argument("--preflight",type=Path); a.add_argument("--preflight-sha")
    args=a.parse_args();rid=recipe()[0]
    if args.action=="verify":
        b=assets(args.assets,rid)
        print(json.dumps(dict(model_release=rid,seeds=5,dual_members=len(b["dual"])-1,card_files=len(b["card"]),
                              ordered_features=len(b["columns"]),f14_sha256=sha256(b["f14"]).hexdigest(),
                              deployment_authorized=False)));return
    if None in (args.pointer,args.backup,args.expected,args.scheduler_lock):
        a.error("explicit pointer, backup, expected SHA and actual scheduler lock required")
    if args.action=="switch":
        if not args.preflight or not args.preflight_sha:
            a.error("switch requires independently reviewed isolated 2C2G --preflight and --preflight-sha")
        qualified_evidence(args.preflight,args.preflight_sha,rid,args.expected)
    with file_lock(args.scheduler_lock) as ok:
        if not ok: raise RuntimeError("scheduler in use; pointer unchanged")
        print(change(args.pointer,args.backup,args.expected,args.assets,args.action=="rollback",args.backup_sha))


if __name__=="__main__":
    main()
