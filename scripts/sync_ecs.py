"""本机与 ECS 的三种单向数据同步；不部署、不改线上调度。"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import inspect
import importlib.util
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
# 同一份标准库 exporter 可在仓库未安装时独立使用，不修改全局导入路径。
_spec = importlib.util.spec_from_file_location("sync_cloud_delta", ROOT / "code/app/sync_cloud_delta.py")
delta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(delta)

REMOTE_ROOT = "/opt/euro_football_pipeline"
REMOTE_PYTHON = REMOTE_ROOT + "/venv/bin/python3"
LOG_NAMES = {"pull": "cloud_delta_sync", "push-absences": "absences_delta_sync",
             "push-coaches": "coach_delta_sync"}


def atomic_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


@contextlib.contextmanager
def sync_lock(path):
    """操作系统释放的独占锁；进程退出或断电无需清理陈旧令牌。"""
    with path.open("a+b") as fh:
        if fh.tell() == 0:
            fh.write(b"0")
            fh.flush()
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def coverage_days(state, days, now):
    if not 1 <= days <= 60:
        raise ValueError("days 必须在 1–60 内")
    if state.exists():
        last = datetime.fromisoformat(json.loads(state.read_text(encoding="utf-8"))["through_utc"])
        elapsed = (now - last).total_seconds() / 86400
        if elapsed < 0:
            raise ValueError("同步水位晚于当前时间")
        requested = max(days, int(elapsed) + 2)
        if requested > 60:
            raise ValueError("断机超过 60 天安全窗，请人工分批补档；不推进水位")
        return requested
    return days


def _alert(subject, message):
    # 既有邮件入口包含项目内部绝对导入，因此只为短子进程显式配置 PYTHONPATH。
    result = subprocess.run([sys.executable, "-B", "-c",
                             "import sys; from app.cloud_scheduler import load_env, send_alert_email; "
                             "load_env(); print('SENT' if send_alert_email(*sys.argv[1:]) else 'SKIPPED')",
                             subject, message], cwd=ROOT, capture_output=True, check=True, timeout=30,
                            env={**os.environ, "PYTHONPATH": str(ROOT / "code"), "PYTHONIOENCODING": "utf-8"})
    logging.info("告警邮件 %s", result.stdout.decode("utf-8", errors="replace").strip())


def notify(command, message):
    try:
        _alert(f"[本地同步告警] {command}", message)
    except Exception as exc:
        logging.error("发送告警异常：%s", type(exc).__name__)


def retry(action, delay=15):
    for attempt in range(3):
        try:
            return action()
        except (OSError, subprocess.SubprocessError) as exc:
            logging.warning("传输失败 %s/3: %s", attempt + 1, type(exc).__name__)
            if attempt == 2:
                raise
            time.sleep(delay * (2 ** attempt))


class Transport:
    def __init__(self, host, key):
        if not host or host.startswith("-") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-" for c in host):
            raise ValueError("非法 ECS 主机")
        self.target = "root@" + host
        self.options = ["-i", str(key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]

    def _run(self, program, args, **kwargs):
        result = subprocess.run([program, *self.options, *args], stderr=subprocess.PIPE,
                                timeout=600, check=False, **kwargs)
        if result.stderr:
            logging.info("%s", result.stderr.decode("utf-8", errors="replace").strip())
        result.check_returncode()
        return result

    def ssh(self, command, **kwargs):
        return self._run("ssh", [self.target, command], **kwargs)

    def scp(self, path, remote):
        return self._run("scp", [str(path), f"{self.target}:{remote}"])


def _export_bundle(root, days, stream, export):
    """以下函数及同版 stdlib exporter 经 SSH stdin 调用，无需 ECS 安装新版本。"""
    import contextlib
    import hashlib
    import io
    import json
    from pathlib import Path
    import shutil
    import tarfile
    import tempfile
    import time
    from types import SimpleNamespace

    root = Path(root)
    with tempfile.TemporaryDirectory(prefix="football-sync-") as temp:
        stage = Path(temp)
        db = stage / "delta.sqlite3"
        with contextlib.redirect_stdout(__import__("sys").stderr):
            export(SimpleNamespace(db=root / "data/europe_football.sqlite3", out=db,
                                   days=days, since=None, include_fixtures=True, authority=None))
        feed = root / "output/studio_feed"
        cutoff = time.time() - days * 86400
        latest = feed / "latest_picks.json"
        if not latest.is_file():
            raise ValueError("missing latest_picks.json")
        paths = [latest, *(p for p in [*feed.glob("*.csv"), *feed.glob("*/*.csv")]
                           if p.is_file() and p.stat().st_mtime >= cutoff)]
        files = {"delta.sqlite3": db}
        total = db.stat().st_size
        if len(paths) >= 9999 or total > 512 * 1024 * 1024:
            raise ValueError("snapshot too large")
        for src in paths:
            if src.is_symlink() or not src.resolve().is_relative_to(feed.resolve()):
                raise ValueError("unsafe source feed")
            name = "feed/" + src.relative_to(feed).as_posix()
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            # 仅复制已发布的文件，随后对暂存件签名；不将部分传输暴露给本机。
            before = src.stat()
            total += before.st_size
            if total > 512 * 1024 * 1024:
                raise ValueError("snapshot too large")
            shutil.copyfile(src, dest)
            after = src.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise OSError("feed changed during export")
            files[name] = dest
        def digest(path):
            sha = hashlib.sha256()
            with path.open("rb") as src:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    sha.update(chunk)
            return sha.hexdigest()
        manifest = {name: digest(path) for name, path in files.items()}
        with tarfile.open(fileobj=stream, mode="w|gz") as archive:
            for name, path in files.items():
                archive.add(path, arcname=name, recursive=False)
            raw = json.dumps(manifest).encode("utf-8")
            member = tarfile.TarInfo("manifest.json")
            member.size = len(raw)
            archive.addfile(member, io.BytesIO(raw))


def remote_program(days, remote_root=REMOTE_ROOT):
    source = Path(delta.__file__).read_text(encoding="utf-8")
    return ("import sys\n"
            "ns = {'__name__': 'sync_cloud_delta'}\n"
            f"exec(compile({source!r}, 'sync_cloud_delta.py', 'exec'), ns)\n"
            + inspect.getsource(_export_bundle) +
            f"\n_export_bundle({remote_root!r}, {days}, sys.stdout.buffer, ns['export_delta'])\n"
            ).encode("utf-8")


def _safe_member(name):
    parts = name.split("/")
    if any(not part or part in (".", "..") or part.endswith((".", " "))
           or "\\" in part or ":" in part or PurePosixPath(part).is_absolute()
           for part in parts):
        return False
    if os.name == "nt" and any(Path(part).is_reserved() for part in parts):
        return False
    return (name in ("manifest.json", "delta.sqlite3", "feed/latest_picks.json")
            or (parts[0] == "feed" and len(parts) in (2, 3) and name.endswith(".csv")))


def stage_bundle(package, stage):
    """只接收白名单文件、完整散列及完整表；不直接 extract 到现役目录。"""
    # 完整读到 gzip 尾部，避免 tar 在结束标记前已解析完却漏检传输截断。
    with gzip.open(package, "rb") as gz:
        decompressed = 0
        while chunk := gz.read(1024 * 1024):
            decompressed += len(chunk)
            if decompressed > 520 * 1024 * 1024:
                raise ValueError("同步包解压体积超限")
    seen, total = set(), 0
    with tarfile.open(package, "r:gz") as archive:
        for item in archive:
            name = item.name
            total += item.size
            if (not item.isfile() or not _safe_member(name) or name.casefold() in seen
                    or total > 512 * 1024 * 1024 or len(seen) >= 10000):
                raise ValueError(f"非法同步包条目：{name}")
            seen.add(name.casefold())
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    manifest_path = stage / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = {p.relative_to(stage).as_posix(): p for p in stage.rglob("*") if p.is_file() and p != manifest_path}
    if (not {"delta.sqlite3", "feed/latest_picks.json"} <= files.keys()
            or manifest != {n: delta._pack_digest(p) for n, p in files.items()}):
        raise ValueError("同步包缺件或散列不匹配")
    json.loads(files["feed/latest_picks.json"].read_text(encoding="utf-8-sig"))
    with contextlib.closing(delta.open_readonly_db(files["delta.sqlite3"])) as conn:
        if conn.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("SQLite 同步包损坏")
        if not all(delta._has_table(conn, table) for table in (*delta.TABLES, *delta.FIXTURE_TABLES)):
            raise ValueError("同步包缺少必需表")
    return files["delta.sqlite3"], stage / "feed"


def publish_feed(stage, target, scratch):
    """整包预检/备份后才逐文件原子替换；操作异常回滚，不删历史文件。"""
    staged = sorted((p for p in stage.rglob("*") if p.is_file()),
                    key=lambda p: p.name == "latest_picks.json")
    items = []
    for src in staged:
        rel = src.relative_to(stage)
        dst = target / rel
        if not dst.resolve().is_relative_to(target.resolve()) or any(p.is_symlink() for p in [dst, *dst.parents] if p != target.parent):
            raise ValueError("看板目标路径越界或为链接")
        dst.parent.mkdir(parents=True, exist_ok=True)
        save = scratch / rel
        if dst.exists():
            save.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst, save)
        items.append((src, dst, save))
    done = []
    try:
        for src, dst, save in items:
            os.replace(src, dst)
            done.append((dst, save))
    except OSError:
        for dst, save in reversed(done):
            if save.exists():
                os.replace(save, dst)
            else:
                dst.unlink()
        raise


def pull(args, root, runtime, transport):
    now = datetime.now(timezone.utc)
    state = runtime / "cloud_delta_sync_state.json"
    days = coverage_days(state, args.days, now)
    logging.info("开始拉取最近 %s 天（dry_run=%s）", days, args.dry_run)
    with tempfile.TemporaryDirectory(prefix="pull-", dir=runtime) as temp:
        tmp = Path(temp)
        package = tmp / "bundle.tar.gz"

        def fetch():
            command = f"cd {REMOTE_ROOT} && sudo -u football env PYTHONDONTWRITEBYTECODE=1 {REMOTE_PYTHON} -B -"
            with package.open("wb") as stream:
                transport.ssh(command, input=remote_program(days), stdout=stream)

        retry(fetch)
        incoming, feed = stage_bundle(package, tmp / "staged")
        counts = delta.merge_delta(SimpleNamespace(input=incoming, db=root / "data/europe_football.sqlite3",
                                                  dry_run=args.dry_run))
        conflicts = {table: x[3] for table, x in counts.items() if x[3]}
        logging.info("合并统计 %s", counts)
        if not args.dry_run:
            publish_feed(feed, root / "output/studio_feed", tmp / "previous")
            os.replace(package, runtime / "cloud_sync_latest.tar.gz")
            atomic_json(state, {"through_utc": now.isoformat(), "days": days})
        # 赛后上游偶尔修订的客观事件表保留本机版、仅记日志；仅核心交易与快照表同键冲突发邮件告警。
        silent_tables = {"fixtures", "fixture_events", "fixture_odds"}
        alert_conflicts = {table: n for table, n in conflicts.items() if table not in silent_tables}
        if alert_conflicts and not args.dry_run:
            notify("pull 同键冲突（未覆盖）", str(alert_conflicts))
        return 0


def push(args, root, runtime, transport):
    absences = args.command == "push-absences"
    label = "absences" if absences else "coach"
    script = "sync_absences_tm.py" if absences else "sync_coaches_tm.py"
    latest = runtime / f"{label}_delta_latest.json"
    pending = runtime / f"{label}_delta_pending.json"
    scan_code = 0
    if args.dry_run or not pending.exists():
        # 只把本次完整生成且有成功批次的包置为待发，失败后下轮优先重投。
        with tempfile.TemporaryDirectory(prefix=label + "-", dir=runtime) as temp:
            generated = Path(temp) / latest.name
            command = [sys.executable, "-B", "-u", f"code/ingest/{script}"]
            if absences:
                command += ["--leagues", args.leagues, "--export-json", str(generated)]
                if args.dry_run:
                    command += ["--export-only"]
            else:
                command += ["--sync-league-changes", "--changed-out", str(generated)]
                if args.dry_run:
                    command += ["--dry-run"]
            result = subprocess.run(command, cwd=root, capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", timeout=1800, check=False,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"})
            scan_code = result.returncode
            logging.info("%s%s", result.stdout, result.stderr)
            payload = json.loads(generated.read_text(encoding="utf-8-sig"))
            if not args.dry_run:
                if payload.get("runs" if absences else "clubs"):
                    atomic_json(pending, payload)
                os.replace(generated, latest)
            if args.dry_run or not pending.exists():
                return scan_code

    def upload():
        stage = f"/tmp/euro_football_{label}_delta_{uuid.uuid4().hex}.json"
        transport.scp(pending, stage)
        # 唯一暂存文件，沿用旧端 importer（自身锁与事务）。连接中断重投时仍是同一业务包。
        transport.ssh(f"trap 'rm -f -- {stage}' EXIT; chmod 0644 {stage} && cd {REMOTE_ROOT} && "
                      f"sudo -u football env PYTHONDONTWRITEBYTECODE=1 {REMOTE_PYTHON} -B code/ingest/{script} --import-json {stage}")

    retry(upload)
    pending.unlink()
    return scan_code


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in LOG_NAMES:
        p = sub.add_parser(command)
        p.add_argument("--ecs-host", default=os.getenv("ECS_HOST", "39.108.73.127"))
        p.add_argument("--ssh-key", type=Path, default=Path(os.getenv("ECS_SSH_KEY", str(Path.home() / ".ssh" / "aliyun_ecs_ed25519"))))
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--startup-delay", type=int, default=15)
        if command == "pull":
            p.add_argument("--days", type=int, default=14)
        if command == "push-absences":
            p.add_argument("--leagues", default="英超,西甲,德甲,意甲,法甲")
    args = parser.parse_args(argv)
    runtime = root / "data/runtime"
    logs = runtime / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger()
    handler = logging.FileHandler(logs / f"{LOG_NAMES[args.command]}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s"))
    console = logging.StreamHandler()
    log.addHandler(handler)
    log.addHandler(console)
    log.setLevel(logging.INFO)
    try:
        if not 0 <= args.startup_delay <= 60:
            raise ValueError("startup-delay 必须在 0–60 秒内")
        with sync_lock(logs / "sync_ecs.lock"):
            if args.startup_delay:
                time.sleep(args.startup_delay)
            transport = Transport(args.ecs_host, args.ssh_key)
            result = (pull if args.command == "pull" else push)(args, root, runtime, transport)
            if result:
                notify(args.command, f"采集退出码 {result}，成功批次已单独处理")
            return result
    except Exception as exc:
        logging.error("同步失败：%s", exc)
        notify(args.command, f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        for h in (handler, console):
            log.removeHandler(h)
            h.close()


if __name__ == "__main__":
    raise SystemExit(main())
