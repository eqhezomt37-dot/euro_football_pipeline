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
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
LAYERS = ("infrastructure", "dataprep", "prediction", "products", "bases", "verification", "release")
PROD = {"code", "model", "web_studio"}
EXCEPTION = ("infrastructure.executor", "dataprep.clock")
DOCS = ("README.md", "AGENTS.md", *(f"docs/nextgen/{name}.md" for name in
        ("AGENTS", "ARCHITECTURE", "HANDOFF", "FINDINGS", "evidence/README")))
DEBTS = ("scripts_train", "scripts_eval", "sys_path", "core_exceptions")
RATCHET = "configs/architecture_ratchet.json"
SKIP = {"__pycache__", "node_modules", "venv"}
MUTATORS = {"insert", "append", "extend", "remove", "pop", "clear", "reverse", "sort", "__setitem__", "__delitem__", "__iadd__"}


def _python_files(root):
    # Git 工作区既涵盖待提交源码，也不会把本机未跟踪的缓存、运行产物算进基线。
    if (root / ".git").exists():
        names = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "*.py"])
        for raw in names.split(b"\0"):
            if raw:
                p = root / os.fsdecode(raw)
                if not p.is_symlink() and p.is_file():
                    yield p
        return
    for folder, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP
                   and not (Path(folder) == root and d in {"artifacts", "output", "data"})]
        for name in names:
            if name.endswith(".py") and not Path(folder, name).is_symlink():
                yield Path(folder, name)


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


def _scan(root, errors):
    actual = {key: set() for key in DEBTS}
    files = {p.relative_to(root).as_posix(): p for p in _python_files(root)}
    modules = {rel: rel[:-3].replace("/", ".").removesuffix(".__init__") for rel in files}
    known = set(modules.values())
    imports = {}
    for rel, p in files.items():
        mod = modules[rel]
        if re.fullmatch(r"scripts/(kaggle|eval)_m3_[^/]+\.py", rel):
            actual["scripts_train" if p.name.startswith("kaggle") else "scripts_eval"].add(rel)
        source = p.read_text(encoding="utf-8-sig")
        try:
            tree = ast.parse(source, filename=rel)
            if "sys" in source and "path" in source:
                actual["sys_path"].update(rel + "::" + s for s in _path_writes(tree))
            pkg = mod if p.name == "__init__.py" else mod.rpartition(".")[0]
            imports[mod] = set(_imports(tree, pkg, known))
        except (SyntaxError, ImportError) as exc:
            errors.append(f"{rel}: invalid static source/import: {exc}")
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
    return actual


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


def inspect_fitness(root):
    """健康脚本的唯一接口；actual ⊆ registered，允许还债但不得用一个新身份抵消一个旧身份。"""
    root = Path(root)
    errors = []
    actual = _scan(root, errors)
    registered = {key: set() for key in DEBTS}
    try:
        raw = json.loads((root / RATCHET).read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict) or set(raw) != set(DEBTS):
            raise ValueError("invalid debt categories")
        for key, values in raw.items():
            if not isinstance(values, list) or not all(isinstance(x, str) and x for x in values) or len(set(values)) != len(values):
                raise ValueError(f"invalid or duplicate identities: {key}")
            registered[key] = set(values)
    except (OSError, ValueError) as exc:
        errors.append(f"{RATCHET}: {exc}")
    retired = {}
    for key in DEBTS:
        errors.extend(f"new debt {key}: {s}" for s in sorted(actual[key] - registered[key]))
        retired[key] = sorted(registered[key] - actual[key])
    errors.extend(_document_errors(root))
    errors.extend(_check_config(root))
    return {"errors": sorted(errors), "actual": {k: sorted(s) for k, s in actual.items()},
            "registered": {k: sorted(s) for k, s in registered.items()}, "retired": retired}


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
