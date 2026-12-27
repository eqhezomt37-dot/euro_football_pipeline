"""C0 A/B 门禁：不导入业务模块；健康脚本与 pytest 使用同一个现场扫描。"""
import ast
from collections import Counter
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
import json
import os
from pathlib import Path
import re
import subprocess
import tokenize
from urllib.parse import unquote, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ("infrastructure", "dataprep", "prediction", "products", "bases", "verification", "release")
PROD = {"code", "model", "web_studio"}
EXCEPTION = ("infrastructure.executor", "dataprep.clock")
# 本轮已彻底切断的 V4 -> 旧生产/采集入口薄桥，禁止在 V4 核心层回流。
FORBIDDEN_V4_LEGACY_BRIDGES = {
    "model.pipelines.predict_daily",
    "model.pipelines.predict_addons",
    "model.policy.auto_adapt",
    "model.registry.deployment",
    "code.ingest.sync_ultra_5dollar",
    "ingest.sync_ultra_5dollar",
}
DOCS = ("README.md", "AGENTS.md", *(f"docs/nextgen/{name}.md" for name in
        ("AGENTS", "ARCHITECTURE", "HANDOFF", "FINDINGS", "evidence/README")))
DEBTS = ("scripts_train", "scripts_eval", "sys_path", "core_exceptions")
RATCHET = "configs/architecture_ratchet.json"
SKIP = {"__pycache__", "node_modules", "venv"}
MUTATORS = {"insert", "append", "extend", "remove", "pop", "clear", "reverse", "sort", "__setitem__", "__delitem__", "__iadd__"}


def inventory(root):
    # Git 工作区涵盖待提交源码及文档，排除忽略产物、已删除文件和符号链接。
    if (root / ".git").exists():
        names = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"])
        paths = (Path(os.fsdecode(raw)) for raw in set(names.split(b"\0")) if raw)
    else:
        def walk():
            for folder, dirs, names in os.walk(root):
                dirs[:] = [d for d in dirs if d not in SKIP and (not d.startswith(".") or d == ".github")]
                yield from (Path(folder, name).relative_to(root) for name in names)
        paths = walk()
    return sorted(p for p in paths if not (root / p).is_symlink() and (root / p).is_file())


def _imports(tree, package, known):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                child = f"{base}.{alias.name}"
                yield child if child in known else base


def _path_writes(tree):
    """身份以文件、词法作用域、写操作及参数 + 同址出现序号锁定，不绑定易漂移的行号。"""
    sys_names = {"sys"}
    paths = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            sys_names.update(a.asname or a.name for a in node.names if a.name == "sys")
        if isinstance(node, ast.ImportFrom) and node.module == "sys":
            paths.update(a.asname or a.name for a in node.names if a.name == "path")

    def is_path(n):
        return (isinstance(n, ast.Attribute) and n.attr == "path"
                and isinstance(n.value, ast.Name) and n.value.id in sys_names
                or isinstance(n, ast.Name) and n.id in paths)

    def walk(node, scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            scope += node.name + "."
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in MUTATORS and is_path(node.func.value):
                yield (scope.rstrip(".") or "<module>") + ": " + ast.unparse(node)
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
            targets = node.targets if hasattr(node, "targets") else (node.target,)
            if any(is_path(t) or isinstance(t, ast.Subscript) and is_path(t.value) for t in targets):
                yield (scope.rstrip(".") or "<module>") + ": " + ast.unparse(node)
        for child in ast.iter_child_nodes(node):
            yield from walk(child, scope)

    counts = Counter(walk(tree, ""))
    return [identity + (f" #{i}" if i > 1 else "") for identity, n in counts.items() for i in range(1, n + 1)]


def _scan(root, files, health_files, errors):
    actual = {key: set() for key in DEBTS}
    modules = {p: ".".join(p.with_suffix("").parts).removesuffix(".__init__") for p in files | health_files}
    known = {modules[p] for p in files}
    health_known = {modules[p] for p in health_files}
    same_modules = known == health_known
    imports = {}
    python_stats = {}
    # 同一份源码只读、解析一次，静态导入同时供门禁和趋势统计使用。
    for p, mod in modules.items():
        rel = p.as_posix()
        in_gate = p in files
        if in_gate and re.fullmatch(r"scripts/(kaggle|eval)_m3_[^/]+\.py", rel):
            actual["scripts_train" if p.name.startswith("kaggle") else "scripts_eval"].add(rel)
        loc = fanout = 0
        try:
            with tokenize.open(root / p) as source_file:
                source = source_file.read()
            if p in health_files:
                loc = len(source.splitlines())  # 物理行，包括注释和空行。
            tree = ast.parse(source, filename=rel)
            if in_gate and "sys" in source and "path" in source:
                actual["sys_path"].update(rel + "::" + s for s in _path_writes(tree))
            pkg = mod if p.name == "__init__.py" else mod.rpartition(".")[0]
            if in_gate:
                imports[mod] = set(_imports(tree, pkg, known))
            if p in health_files:
                direct = imports[mod] if in_gate and same_modules else set(_imports(tree, pkg, health_known))
                fanout = len((direct & health_known) - {mod})
        except (SyntaxError, ImportError, UnicodeError) as exc:
            if in_gate:
                errors.append(f"{rel}: invalid static source/import: {exc}")
        if p in health_files:
            python_stats[p] = (loc, fanout)
    graph = {}
    for mod, direct in imports.items():
        layer = mod.partition(".")[0]
        in_graph = layer in LAYERS or layer == "football_cli"
        if not in_graph and layer not in PROD:
            continue
        if in_graph:
            graph[mod] = set()
        # 穿过仓内普通辅助模块；不能把违规边藏在 scripts/helper.py 里。
        # 核心节点单独入图，不把经 executor -> clock 的合法下游误算成新的直接例外。
        todo = [(dep,) for dep in sorted(direct)]
        seen = set()
        while todo:
            path = todo.pop()
            dep = path[-1]
            target = dep.partition(".")[0]
            edge = " -> ".join((mod, *path))
            # 脚本是入口，核心层经普通辅助模块间接进入脚本也属于反向依赖。
            if target == "scripts" and layer in LAYERS:
                errors.append(f"forbidden script import: {edge}")
            if layer in LAYERS and dep in FORBIDDEN_V4_LEGACY_BRIDGES:
                errors.append(f"forbidden retired V4 bridge: {edge}")
            if target in {"legacy", "research"}:
                errors.append(f"forbidden historical import: {edge}")
            elif target in LAYERS or target == "football_cli":
                if not in_graph:
                    continue
                if dep not in known:
                    errors.append(f"missing core module: {edge}")
                else:
                    graph[mod].add(dep)
                if (mod, dep) == EXCEPTION and len(path) == 1:
                    actual["core_exceptions"].add(edge)
                elif layer in LAYERS and (target == "football_cli" or LAYERS.index(target) > LAYERS.index(layer)):
                    errors.append(f"reverse layer: {edge}")
            elif dep in imports and dep not in seen:
                seen.add(dep)
                todo.extend((*path, d) for d in sorted(imports[dep]))
    try:
        tuple(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        errors.append("import cycle: " + " -> ".join(exc.args[1]))
    return actual, python_stats


def _document_errors(root):
    # 本地 inline / reference destination；忽略围栏、代码片段、外部地址、纯锚点。
    inline = re.compile(r"\]\(\s*(?:<([^>]+)>|((?:\\.|\([^()\s]*\)|[^()\s])+))")
    reference = re.compile(r"^ {0,3}\[[^\]]+\]:\s*(?:<([^>]+)>|(\S+))")
    for rel in DOCS:
        p = root / rel
        if not p.is_file():
            yield f"missing document: {rel}"
            continue
        fence = ""
        for lineno, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
            marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
            if fence:
                if marker and marker[1].startswith(fence) and not marker[2].strip():
                    fence = ""
                continue
            if marker:
                fence = marker[1]
                continue
            line = re.sub(r"(`+).*?\1", "", line)
            for pat in (inline, reference):
                for match in pat.finditer(line):
                    raw = next(x for x in match.groups() if x is not None)
                    link = urlsplit(re.sub(r"\\([()])", r"\1", raw))
                    if link.scheme or link.netloc or not link.path:
                        continue
                    dest = (root / unquote(link.path).lstrip("/") if link.path.startswith("/")
                            else p.parent / unquote(link.path))
                    if not dest.exists():
                        yield f"broken document link: {rel}:{lineno} -> {raw}"


def _check_config(root):
    """只检这三个冻结标量；不引入 YAML 依赖或假装解析任意 YAML。"""
    p = root / "configs/research_base_v1.yaml"
    if not p.is_file():
        return ["missing config: configs/research_base_v1.yaml"]
    lines = [s.split("#", 1)[0].rstrip() for s in p.read_text(encoding="utf-8-sig").splitlines()]
    # 要求唯一的顶层 status/stress 块与两个直属字段；其他段、嵌套和注释不作证据。
    # 非本合同的 YAML 键语法（复杂键、重复文档等）不猜测，避免同名带引号键覆盖红线。
    if any(s and not s.startswith(" ") and not re.match(r"^[A-Za-z_]\w*\s*:", s) for s in lines):
        return ["frozen config: unsupported top-level YAML key or multiple documents"]
    status = [s for s in lines if re.match(r"^status\s*:", s)]
    blocks = [i for i, s in enumerate(lines) if re.match(r"^stress\s*:", s)]
    if (len(status) != 1 or not re.fullmatch(r"""status\s*:\s*(["']?)frozen_v1\1""", status[0])
            or len(blocks) != 1 or lines[blocks[0]] != "stress:"):
        return ["frozen config: require unique status=frozen_v1 and stress block"]
    values = []
    for s in lines[blocks[0] + 1:]:
        if s and not s.startswith(" "):
            break
        if s:
            values.append(s)
    indent = min((len(s) - len(s.lstrip()) for s in values), default=0)
    fields = [s[indent:] for s in values if s[indent:] and not s[indent:].startswith(" ")]
    if any(not re.match(r"^[A-Za-z_]\w*\s*:", field) for field in fields):
        return ["frozen config: unsupported stress key"]

    def exactly(key, pattern):
        items = [s for s in fields if re.match(key + r"\s*:", s)]
        return len(items) == 1 and bool(re.fullmatch(key + r"\s*:\s*" + pattern, items[0]))
    if not (exactly("season", r"""(["']?)2026-27\1""") and exactly("read_only_stress_only", "true")):
        return ["frozen config: stress requires 2026-27 and boolean read_only_stress_only=true"]
    return []


def diff_ratchet_identities(base_ratchet, head_ratchet):
    """按债务类别返回新增的具体身份，删除旧身份不能抵消新增。"""
    return {key: sorted(set(head_ratchet[key]) - set(base_ratchet[key])) for key in DEBTS}


def _load_ratchet(data):
    raw = json.loads(data)
    if not isinstance(raw, dict) or set(raw) != set(DEBTS):
        raise ValueError("invalid debt categories")
    for key, values in raw.items():
        if not isinstance(values, list) or not all(isinstance(x, str) and x for x in values) or len(set(values)) != len(values):
            raise ValueError(f"invalid or duplicate identities: {key}")
    return raw


def inspect_fitness(root, *, files=None, health_files=(), base=None):
    """健康脚本的唯一接口；actual ⊆ registered，允许还债但不得用一个新身份抵消一个旧身份。"""
    root = Path(root)
    errors = []
    if files is None:
        files = inventory(root)
    python_files = {p for p in files if p.suffix == ".py"}
    if not (root / ".git").exists():
        # 无 Git 的样例目录仍沿用 A/B 门禁的扫描边界。
        python_files = {p for p in python_files if p.parts[0] not in {"artifacts", "output", "data"}
                        and ".github" not in p.parts[:-1]}
    actual, python_stats = _scan(root, python_files, set(health_files), errors)
    registered = {key: [] for key in DEBTS}
    try:
        registered = _load_ratchet((root / RATCHET).read_bytes())
    except (OSError, ValueError) as exc:
        errors.append(f"{RATCHET}: {exc}")
    for key, identities in diff_ratchet_identities(registered, actual).items():
        errors.extend(f"new debt {key}: {s}" for s in identities)
    if base is not None:
        # 使用调用方指定的本地 Git 基线，工作树里的登记表不能自行放行新身份。
        try:
            data = subprocess.check_output(
                ["git", "-C", str(root), "show", "--end-of-options", f"{base}:{RATCHET}"],
                stderr=subprocess.DEVNULL)
            base_ratchet = _load_ratchet(data)
            for key, identities in diff_ratchet_identities(base_ratchet, registered).items():
                errors.extend(f"new registered debt {key}: {s}" for s in identities)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            errors.append(f"{RATCHET}: invalid base {base}: {exc}")
    retired = diff_ratchet_identities(actual, registered)
    errors.extend(_document_errors(root))
    errors.extend(_check_config(root))
    return {"errors": sorted(errors), "actual": {k: sorted(s) for k, s in actual.items()},
            "registered": {k: sorted(s) for k, s in registered.items()}, "retired": retired,
            "python_stats": python_stats}


@pytest.mark.slow
def test_repository_fitness():
    report = inspect_fitness(ROOT)
    assert not report["errors"], "\n".join(report["errors"])
    if any(report["retired"].values()):
        import warnings
        warnings.warn(f"可收紧 architecture_ratchet.json: {report['retired']}", stacklevel=1)


def _fixture(root):
    for name in DOCS:
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# OK\n", encoding="utf-8")
    (root / "configs").mkdir()
    (root / RATCHET).write_text(json.dumps({k: [] for k in DEBTS}), encoding="utf-8-sig")
    (root / "configs/research_base_v1.yaml").write_text(
        'status: frozen_v1\nstress:\n  season: "2026-27"\n  read_only_stress_only: true\n', encoding="utf-8")
    for d in (*LAYERS, "scripts", "code"):
        (root / d).mkdir()
    (root / "dataprep/clock.py").write_text("def now(): pass\n", encoding="utf-8")
    (root / "prediction/engine.py").write_text("from dataprep import clock\n", encoding="utf-8")


def test_legal_dependencies(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "infrastructure/metrics.py").write_text("", encoding="utf-8")
    (tmp_path / "scripts/report.py").write_text("from infrastructure import metrics\n", encoding="utf-8")
    assert inspect_fitness(tmp_path)["errors"] == []


def test_core_cannot_import_scripts(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "scripts/report.py").write_text("", encoding="utf-8")
    (tmp_path / "infrastructure/metrics.py").write_text(
        "def report():\n    from scripts import report\n", encoding="utf-8")
    (tmp_path / "code/helper.py").write_text("import scripts.report as report\n", encoding="utf-8")
    (tmp_path / "prediction/engine.py").write_text("from code import helper\n", encoding="utf-8")
    assert inspect_fitness(tmp_path)["errors"] == [
        "forbidden script import: infrastructure.metrics -> scripts.report",
        "forbidden script import: prediction.engine -> code.helper -> scripts.report",
    ]


def test_transitive_cycle(tmp_path):
    _fixture(tmp_path)
    for a, b in (("a", "b"), ("b", "c"), ("c", "a")):
        (tmp_path / f"prediction/{a}.py").write_text(f"from . import {b} as helper\n", encoding="utf-8")
    assert any("import cycle" in e for e in inspect_fitness(tmp_path)["errors"])


def test_reverse_layer_and_exact_exception(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "prediction/engine.py").write_text("from products import policy\n", encoding="utf-8")
    (tmp_path / "infrastructure/executor.py").write_text("from dataprep import clock\nimport dataprep.odds\n", encoding="utf-8")
    (tmp_path / "dataprep/odds.py").write_text("", encoding="utf-8")
    (tmp_path / "products/policy.py").write_text("", encoding="utf-8")
    r = inspect_fitness(tmp_path)
    assert "reverse layer: prediction.engine -> products.policy" in r["errors"]
    assert "reverse layer: infrastructure.executor -> dataprep.odds" in r["errors"]
    assert r["actual"]["core_exceptions"] == ["infrastructure.executor -> dataprep.clock"]


def test_production_imports_research(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "code/a.py").write_text("import research.x\n", encoding="utf-8")
    (tmp_path / "scripts/helper.py").write_text("from products import policy\n", encoding="utf-8")
    (tmp_path / "products/policy.py").write_text("", encoding="utf-8")
    (tmp_path / "prediction/tunnel.py").write_text("from scripts import helper\n", encoding="utf-8")
    errors = inspect_fitness(tmp_path)["errors"]
    assert "forbidden historical import: code.a -> research.x" in errors
    assert "reverse layer: prediction.tunnel -> scripts.helper -> products.policy" in errors


def test_debt_subset_not_count(tmp_path):
    _fixture(tmp_path)
    old, new = (tmp_path / f"scripts/eval_m3_{s}.py" for s in ("old", "new"))
    old.write_text("import sys as s\ns.path.insert(0, 'old')\n", encoding="utf-8")
    actual = inspect_fitness(tmp_path)["actual"]
    (tmp_path / RATCHET).write_text(json.dumps(actual), encoding="utf-8-sig")
    assert not inspect_fitness(tmp_path)["errors"]
    old.rename(new)
    r = inspect_fitness(tmp_path)
    assert {k: len(v) for k, v in r["actual"].items()} == {k: len(v) for k, v in actual.items()}
    assert any("new debt scripts_eval:" in e for e in r["errors"])
    new.rename(old)
    old.write_text("import sys as s\ns.path.insert(0, 'other')\n", encoding="utf-8")
    assert any("new debt sys_path:" in e for e in inspect_fitness(tmp_path)["errors"])
    old.unlink()
    r = inspect_fitness(tmp_path)
    assert not r["errors"] and r["retired"] == actual


def test_ratchet_identity_diff():
    old, other, new = (f"scripts/eval_m3_{s}.py" for s in ("old", "other", "new"))
    empty = {key: [] for key in DEBTS}
    base = {**empty, "scripts_eval": [old, other]}
    assert diff_ratchet_identities(base, {**empty, "scripts_eval": [old]}) == empty
    expected = {**empty, "scripts_eval": [new]}
    # 等量替换、净减少以及直接追加都不能掩盖新身份。
    for identities in ([old, new], [new], [old, other, new]):
        assert diff_ratchet_identities(base, {**empty, "scripts_eval": identities}) == expected


def test_document_link_and_frozen_boundary(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "README.md").write_text("```py\n[ignore](example.py)\n```\n[broken](no-file.md)\n", encoding="utf-8")
    config = tmp_path / "configs/research_base_v1.yaml"
    config.write_text(config.read_text().replace("true", '"true"') + "\nother:\n  read_only_stress_only: true\n", encoding="utf-8")
    errors = inspect_fitness(tmp_path)["errors"]
    assert len(errors) == 2 and any("no-file.md" in e for e in errors) and any("frozen config" in e for e in errors)


def test_git_inventory_includes_pending_sources_not_ignored_outputs(tmp_path):
    _fixture(tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("generated/\n", encoding="utf-8")
    (tmp_path / "generated").mkdir()
    (tmp_path / "generated/scratch.py").write_text("import sys\nsys.path.append('unused')\n", encoding="utf-8")
    (tmp_path / "scripts/kaggle_m3_new.py").write_text("", encoding="utf-8")
    errors = inspect_fitness(tmp_path)["errors"]
    assert errors == ["new debt scripts_train: scripts/kaggle_m3_new.py"]


def test_resolved_v4_legacy_bridges_blocked(tmp_path):
    _fixture(tmp_path)
    (tmp_path / "model/pipelines").mkdir(parents=True)
    (tmp_path / "model/pipelines/predict_addons.py").write_text("", encoding="utf-8")
    (tmp_path / "products/policy.py").write_text(
        "from model.pipelines import predict_addons\n", encoding="utf-8")
    errors = inspect_fitness(tmp_path)["errors"]
    assert "forbidden retired V4 bridge: products.policy -> model.pipelines.predict_addons" in errors
