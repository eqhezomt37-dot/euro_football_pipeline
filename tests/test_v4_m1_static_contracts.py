"""M1 静态合同：不导入业务模块，不连接数据库；新文档合入后自动开验。"""
import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest


ROOT = Path(__file__).resolve().parents[1]
NEXTGEN_DOCS = ROOT / "docs" / "nextgen"
# 唯一反向层级例外仍须参加全图环检测。
LAYERS = ("infrastructure", "dataprep", "prediction", "products", "bases", "verification", "release")
PACKAGES = frozenset((*LAYERS, "legacy"))
CLOCK_EDGE = ("infrastructure.executor", "dataprep.clock")


def _sources():
    return [ROOT / "football_cli.py", *(p for name in sorted(PACKAGES)
                                       for p in sorted((ROOT / name).rglob("*.py")))]
UNFROZEN = "unfrozen_pending_m2_dual_base"
DOCS = ("HANDOFF.md", "EXECUTION_PLAN.md", "DECISIONS.md")
# cc5912c 固定树实盘：27 个 M3、3 个 M4；不从被测目录动态生成白名单。
HISTORICAL = frozenset("""
m3_02_arch_runner m3_03_ablation_runner m3_03_feature_ablation m3_04_window_runner
m3_05_expanded_and_history_runner m3_06_t20_compare m3_06_t20_runner
m3_07_09_zero_retrain_runner m3_07_calibration_sweep m3_08_policy_sweep
m3_09_early_live_contract m3_10_real_ticket_contract m3_10_real_ticket_runner
m3_11_finalist_freeze m3_11_finalist_freeze_runner m3_12_all20_pool_runner
m3_b1_addons_runner m3_b1_big5_runner m3_b1_pipeline m3_eval_cards m3_eval_fast
m3_finalist_gate m3_postprocess m3_pre_freeze_controls m3_protocol m3_schedule_utils
m3_wave_spec m4_01_release_bundle m4_02_monitor_rules m4_03_shadow_gate
""".split())
IDS = {"match_id", "fixture_id"}


def test_historical_inventory():
    expected = {("legacy" if name.startswith("m3_") else "release") + "/" + name + ".py"
                for name in HISTORICAL}
    paths = [*_sources(), *ROOT.glob("m[34]_*.py")]
    actual = {p.relative_to(ROOT).as_posix() for p in paths if re.match(r"m[34]_", p.name)}
    assert actual == expected, f"新增={actual - expected}, 缺失={expected - actual}"


def _has_id(node, aliases):
    """关注被转换的列以及赋值目标；普通分箱的 astype(int) 不是 ID 错误。"""
    return any(
        isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in IDS
        or isinstance(n, ast.Name) and n.id in (IDS | aliases)
        or isinstance(n, ast.Attribute) and n.attr in IDS
        for n in ast.walk(node)
    )


def _native_int(n):
    return (isinstance(n, ast.Name) and n.id == "int"
            or isinstance(n, ast.Constant) and n.value == "int")


def _readonly_connect(call, literals):
    args = {k.arg: k.value for k in call.keywords}
    db = args.get("database") or (call.args[0] if call.args else None)
    if isinstance(db, ast.Name):
        db = literals.get(db.id)
    if isinstance(db, ast.Constant) and db.value == ":memory:":
        return True  # 合成测试内存库不是主库。
    uri = args.get("uri") or (call.args[7] if len(call.args) > 7 else None)
    if not isinstance(uri, ast.Constant) or uri.value is not True:
        return False
    if isinstance(db, ast.JoinedStr):
        # 动态路径可接受；动态查询参数不能证明只读。
        value = "".join(x.value if isinstance(x, ast.Constant) else "DYNAMIC"
                        for x in db.values)
    elif isinstance(db, ast.Constant) and isinstance(db.value, str):
        value = db.value
    else:
        return False
    parts = urlsplit(value)
    return (parts.scheme == "file" and "DYNAMIC" not in parts.query
            and parse_qs(parts.query, keep_blank_values=True).get("mode") == ["ro"])


def scan_source(source):
    """常见直接调用的保守 AST 检查；不是运行时权限检查或跨模块数据流证明。"""
    tree = ast.parse(source)
    sqlite, connect = {"sqlite3"}, set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            sqlite.update(a.asname or a.name for a in n.names if a.name == "sqlite3")
        if isinstance(n, ast.ImportFrom) and n.module == "sqlite3":
            connect.update(a.asname or a.name for a in n.names if a.name == "connect")
    errors = []

    def scope(root):
        # 名称只在本作用域内跟踪。多重定义的 URI 不当作已证明的常量。
        nodes = []
        def collect(n):
            if n is not root and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope(n)
                return
            nodes.append(n)
            for child in ast.iter_child_nodes(n):
                collect(child)
        collect(root)
        aliases, literals, seen = set(), {}, set()
        assigns = [n for n in nodes if isinstance(n, (ast.Assign, ast.AnnAssign))]
        for n in assigns:
            for target in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if not isinstance(target, ast.Name) or n.value is None:
                    continue
                if _has_id(n.value, aliases):
                    aliases.add(target.id)
                if target.id not in seen:
                    literals[target.id] = n.value
                else:
                    literals.pop(target.id, None)
                seen.add(target.id)
        id_calls = {id(x) for n in assigns if n.value is not None
                    and any(_has_id(t, set()) for t in
                            (n.targets if isinstance(n, ast.Assign) else [n.target]))
                    for x in ast.walk(n.value) if isinstance(x, ast.Call)}
        for n in nodes:
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            cast = isinstance(f, ast.Attribute) and f.attr == "astype"
            dtype = next((k.value for k in n.keywords if k.arg == "dtype"), None)
            if cast and n.args:
                dtype = n.args[0]
            # 字典映射按列单独判定，不能把非 ID 列的 int 算到 ID 上。
            if isinstance(dtype, ast.Dict):
                bad = any(k and _has_id(k, aliases) and _native_int(v)
                          for k, v in zip(dtype.keys, dtype.values))
            else:
                bad = _native_int(dtype) and (id(n) in id_calls or _has_id(n, aliases))
            if bad:
                errors.append((n.lineno, "ID_NATIVE_INT"))
            direct = (isinstance(f, ast.Attribute) and f.attr == "connect"
                      and isinstance(f.value, ast.Name) and f.value.id in sqlite
                      or isinstance(f, ast.Name) and f.id in connect)
            if direct and not _readonly_connect(n, literals):
                errors.append((n.lineno, "SQLITE_NOT_READONLY"))

    scope(tree)
    return errors


@pytest.mark.parametrize("src,expected", [
    ("df['match_id'].astype(int)", "ID_NATIVE_INT"),
    ("df['fixture_id'] = np.array(values, dtype=int)", "ID_NATIVE_INT"),
    ("x = df.match_id\nx.astype(dtype=int)", "ID_NATIVE_INT"),
    ("df.astype({'match_id': int, 'rank': 'int64'})", "ID_NATIVE_INT"),
    ("np.asarray(match_id, dtype=int)", "ID_NATIVE_INT"),
    ("df.astype({'match_id': 'int64', 'bucket': int})", None),
    ("df.match_id.astype(np.int64)", None), ("bins.astype(int)", None),
    ("import sqlite3 as sq\nsq.connect(path)", "SQLITE_NOT_READONLY"),
    ("from sqlite3 import connect as db\ndb('file:x?mode=rw', uri=True)", "SQLITE_NOT_READONLY"),
    ("sqlite3.connect('file:x?mode=ro')", "SQLITE_NOT_READONLY"),
    ("sqlite3.connect('file:x?mode=ro&mode=rw', uri=True)", "SQLITE_NOT_READONLY"),
    ("sqlite3.connect(f'file:{path}?mode=ro', uri=True)", None),
    ("sqlite3.connect(':memory:')", None),
])
def test_ast_examples(src, expected):
    assert [code for _, code in scan_source(src)] == ([expected] if expected else [])


def test_core_red_lines():
    errors = [(str(p.relative_to(ROOT)), line, code)
              for p in _sources()
              if p.relative_to(ROOT).parts[0] != "legacy"
              for line, code in scan_source(p.read_text(encoding="utf-8-sig"))]
    assert not errors, errors


@pytest.mark.parametrize("name", ["prediction/sample_recipe.py", "products/policy.py"])
def test_no_legacy_path_injection(name):
    # 此两模块不需要操作解释器搜索路径；连读取也无须保留。
    tree = ast.parse((ROOT / name).read_text(encoding="utf-8-sig"))
    sys_names = {"sys"} | {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
                           for a in n.names if a.name == "sys"}
    forbidden = [n.lineno for n in ast.walk(tree) if
                 (isinstance(n, ast.Attribute) and n.attr == "path"
                  and isinstance(n.value, ast.Name) and n.value.id in sys_names)
                 or (isinstance(n, ast.ImportFrom) and n.module == "sys"
                     and any(a.name in ("path", "*") for a in n.names))]
    assert not forbidden, f"{name}: 禁止 sys.path 注入: {forbidden}"


def status_errors(docs, config):
    """只核当前断言；日期化旧快照和原文已替代的前半句只用于追溯。"""
    errors = []
    stress = config["protocol"]["data"].get("stress", {})
    if not (stress.get("season") == "2026-27" and stress.get("read_only_stress_only") is True
            and all(stress.get(k) is False for k in (
                "fit_allowed", "calibration_allowed", "tuning_allowed",
                "selection_allowed", "promotion_allowed"))):
        errors.append("config: STRESS_ONLY")
    bad_claims = {
        "A4_UNIQUE": r"A4(?:[_A-Za-z0-9]+)?(?:已|仍|是|为|作为|确认为|锁定为|是当前|为当前)*唯一冠军",
        "WIDTH_LOCKED": r"17/30(?:维|特征|宽度|已|仍|被|永久|正式|继续|硬)*锁(?:死|定|宽)",
        "J1_ELIMINATED": r"J1(?:已|被|已被|正式|彻底|永久)*淘汰",
        "M311_PASS": r"M3\.11(?:冻结卡|已|为|现为|状态|正式|当前|[:：=])*(?:PASS\b|VERIFIED\b|通过晋级)",
        "STRESS_FIT": r"(?:2026-27|26/27)(?:赛季)?(?:允许|可用于|参与|用于)(?:训练|校准|选参|晋级)",
    }
    for name in DOCS:
        lines = []
        m311_section = False
        for i, raw in enumerate(docs[name].splitlines(), 1):
            if re.match(r"^\s*-?\s*\**旧快照[（(]", raw):
                continue
            s = re.sub(r"[\s`*]+", "", raw.split("[SUPERSEDED]")[-1])
            if raw.startswith("#"):
                m311_section = bool(re.match(r"^#+M3\.11(?![0-9])", s))
            # 手册节点标题和“当前处置”分行，不能只检查页首摘要。
            if m311_section and "交接快照" in s and re.search(
                    r"冻结卡(?:已|为|状态|[:：=])*(?:PASS|VERIFIED|通过)", s, re.I):
                errors.append(f"{name}:{i}: M311_PASS")
            lines.append(s)
            for key, pattern in bad_claims.items():
                for match in re.finditer(pattern, s, re.I):
                    # 接受“解除 17/30 锁死”等明确否定，不让本行其他否定词掩盖冲突。
                    if re.search(r"(解除|取消|撤销|不再|不得|禁止|拒绝|并非)$", s[:match.start()]):
                        continue
                    if re.match(r"(?:解读|结论|说法)?(?:已撤销|已失效|不成立)", s[match.end():]):
                        continue
                    errors.append(f"{name}:{i}: {key}")
        if not any(re.search(r"M3\.11[^。；|]{0,32}\bHOLD\b", s, re.ASCII | re.I) for s in lines):
            errors.append(f"{name}: M311_HOLD")
        if not any(re.search(r"(?:2026-27|26/27)[^。；|]{0,30}(?:只读压测|read_only_stress_only)", s)
                   for s in lines):
            errors.append(f"{name}: STRESS_ONLY")
    return errors


def _fixture():
    docs = {name: "旧 M3.11 冻结卡 HOLD；2026-27 永久只读压测。\n" for name in DOCS}
    stress = dict(season="2026-27", read_only_stress_only=True, fit_allowed=False,
                  calibration_allowed=False, tuning_allowed=False, selection_allowed=False,
                  promotion_allowed=False)
    return docs, {"protocol": {"status": UNFROZEN, "data": {"stress": stress}}}


def test_document_agreement():
    docs, config = _fixture()
    docs["DECISIONS.md"] += "解除 17/30 锁死；A4 不是唯一冠军；J1 不淘汰。"
    docs["EXECUTION_PLAN.md"] += "- **旧快照（仅追溯）：** A4 为唯一冠军。"
    assert not status_errors(docs, config)


@pytest.mark.parametrize("bad,code", [
    ("M3.11 冻结卡 PASS", "M311_PASS"), ("A4 为唯一冠军", "A4_UNIQUE"),
    ("17/30 特征锁死", "WIDTH_LOCKED"), ("J1 已淘汰", "J1_ELIMINATED"),
    ("2026-27 允许训练", "STRESS_FIT"),
    ("#### M3.11 决赛\n- **交接快照：** 旧冻结卡为 PASS。", "M311_PASS"),
])
def test_document_conflict(bad, code):
    docs, config = _fixture()
    docs["EXECUTION_PLAN.md"] += bad
    assert any(e.endswith(code) for e in status_errors(docs, config))


@pytest.mark.parametrize("missing,code", [("HOLD", "M311_HOLD"), ("只读压测", "STRESS_ONLY")])
def test_missing_current_evidence(missing, code):
    docs, config = _fixture()
    docs["HANDOFF.md"] = docs["HANDOFF.md"].replace(missing, "未知")
    assert status_errors(docs, config) == [f"HANDOFF.md: {code}"]


def test_config_fails_closed():
    docs, config = _fixture()
    config["protocol"]["data"]["stress"]["promotion_allowed"] = True
    assert status_errors(docs, config) == ["config: STRESS_ONLY"]


def test_repository_phase2_documents():
    # 两个并行分支的合并顺序独立：仅旧版已知状态跳过；拼错或删除门控字段不能绿灯。
    cfg = json.loads((ROOT / "configs/m3_preregistration.yaml").read_text(encoding="utf-8-sig"))
    protocol = cfg["protocol"]
    if protocol["version"] == "v4_m3_preregistration_v1" and protocol["status"] == "PREREGISTRATION_ONLY":
        pytest.skip("cc5912c 旧配置：文档分支合入后自动校验")
    assert protocol["status"] == UNFROZEN
    errors = status_errors({n: (NEXTGEN_DOCS / n).read_text(encoding="utf-8-sig") for n in DOCS}, cfg)
    assert not errors, errors


def _project_imports(source, package, modules):
    """绝对/相对、直接/别名、from package import module 均还原为同一个模块名。"""
    deps = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            deps.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                child = f"{base}.{alias.name}"
                deps.add(child if child in modules else base)
    return {dep for dep in deps if dep.partition(".")[0] in PACKAGES | {"football_cli", "v4", "matchdata"}}


def test_top_level_package_inventory():
    # 现役 model 不属于下一代工程，仍须保留；不容许用旧壳或空包凑数。
    assert not (ROOT / "matchdata").exists() and not (ROOT / "matchdata.py").exists()
    assert not (ROOT / "v4").exists() and not (ROOT / "v4.py").exists()
    assert {p.parent.name for p in ROOT.glob("*/__init__.py")} == PACKAGES | {"model"}
    assert {p.name for p in ROOT.glob("*.py")} == {"football_cli.py"}
    for name in PACKAGES:
        assert any(p.name != "__init__.py" for p in (ROOT / name).rglob("*.py")), name


def test_v4_import_layer_boundaries():
    files = {".".join(path.relative_to(ROOT).with_suffix("").parts).removesuffix(".__init__"): path
             for path in _sources()}
    graph = {}
    for module, path in files.items():
        layer = module.partition(".")[0]
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        deps = _project_imports(path.read_text(encoding="utf-8-sig"), package, files)
        assert deps <= files.keys(), (module, deps - files.keys())
        graph[module] = deps
        if layer == "legacy":
            continue  # 历史代码可引用核心，但仍参与全图环检查。
        for dep in deps:
            target = dep.partition(".")[0]
            assert target != "legacy", (module, dep)
            if module != "football_cli" and (module, dep) != CLOCK_EDGE:
                assert target in LAYERS and LAYERS.index(target) <= LAYERS.index(layer), (module, dep)
    # 空扫描、空边集或某一层消失均不得通过；跨目录例外不免除环检查。
    assert {mod.partition(".")[0] for mod in graph} == PACKAGES | {"football_cli"}
    assert any(graph.values()), "未发现任何工程内依赖"
    tuple(TopologicalSorter(graph).static_order())


@pytest.mark.parametrize("statement,package,target", [
    ("import legacy.m3_protocol as proto", "dataprep", "legacy.m3_protocol"),
    ("from legacy import m3_protocol as proto", "dataprep", "legacy.m3_protocol"),
    ("from . import clock", "dataprep", "dataprep.clock"),
    ("from ..clock import DecisionContext", "dataprep.features", "dataprep.clock"),
])
def test_ast_recognizes_project_imports(statement, package, target):
    assert _project_imports(statement, package, {target}) == {target}
