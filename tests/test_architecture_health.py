"""C 类只计趋势；在真实仓库与反例里跑 CLI，严格模式引用 A/B 的同一份判断。"""
import codecs
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/check_architecture_health.py"


def run(root, *args):
    return subprocess.run([sys.executable, "-B", str(SCRIPT), "--root", str(root), *map(str, args)],
                          capture_output=True, cwd=root)


def test_real_repository_json(tmp_path):
    """在轻量临时仓库验 CLI 输出；真实仓库全树扫描由 fitness 测试单独验一次。"""
    from test_architecture_fitness import _fixture

    _fixture(tmp_path)
    for directory in ("legacy", "research", "model", "tests", "code"):
        (tmp_path / directory).mkdir(exist_ok=True)
        (tmp_path / directory / "sample.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "tests" / "test_one.py").write_text("def test_one():\n    assert True\n", encoding="utf-8")
    for i in range(10):
        (tmp_path / "scripts" / f"sample_{i}.py").write_text("VALUE = 1\n", encoding="utf-8")
    output = tmp_path / "health.json"
    proc = run(tmp_path, "--strict", "--json-out", output)
    assert proc.returncode == 0, proc.stderr.decode()
    raw = output.read_bytes()
    assert raw.startswith(codecs.BOM_UTF8)
    data = json.loads(raw)
    assert not data["gate_errors"] and "subprocess" in data["limitations"]
    assert {"research", "legacy", "code", "tests"} <= data["files_by_top_dir"].keys()
    assert all(data["python_loc"][k] > 0 for k in ("core", "scripts", "legacy", "research", "tests"))
    assert data["test_files"] == 1 and data["test_tree_loc"] == data["python_loc"]["tests"]
    assert data["markdown_files"] > 0
    for key, metric in (("largest_python_files", "loc"), ("static_local_fanout", "modules")):
        rows = data[key]
        assert len(rows) == 10 and rows == sorted(rows, key=lambda r: (-r[metric], r["path"]))
        assert all((tmp_path / row["path"]).is_file() for row in rows)
    for k, v in data["debt_by_kind"].items():
        assert v["actual"] <= v["registered"]
        if k in ("scripts_train", "scripts_eval"):
            assert data["m3_entrypoints"][k] == v["actual"]


def test_virtual_repo_and_strict_failure(tmp_path):
    from test_architecture_fitness import DOCS, _fixture
    _fixture(tmp_path)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_one.py").write_text("def test_one():\n    assert True\n", encoding="utf-8")
    # 两种写法引用同一本地模块，不重复计入扇出；外部库不计。
    (tmp_path / "prediction/engine.py").write_text(
        "from dataprep import clock\nfrom dataprep.clock import now\nimport math\n", encoding="utf-8")
    proc = run(tmp_path, "--strict")
    assert proc.returncode == 0, proc.stderr.decode()
    report = json.loads(proc.stdout)
    assert report["test_files"] == 1 and report["test_tree_loc"] == 2
    assert report["python_loc"]["core"] == 4 and report["markdown_files"] == len(DOCS)
    assert report["static_local_fanout"][0] == {"path": "prediction/engine.py", "modules": 1}
    # B 类新增入口：趋势模式仍可读数，strict 必须带身份失败。
    (tmp_path / "scripts/eval_m3_unregistered.py").write_text("# invalid debt\n", encoding="utf-8")
    assert run(tmp_path).returncode == 0
    proc = run(tmp_path, "--strict")
    fail = json.loads(proc.stdout)
    assert proc.returncode != 0 and fail["m3_entrypoints"]["scripts_eval"] == 1
    assert "scripts/eval_m3_unregistered.py" in "\n".join(fail["gate_errors"])
    assert not any(tmp_path.rglob("__pycache__")) and not any(tmp_path.rglob(".pytest_cache"))


def test_strict_rejects_replaced_ratchet_identity(tmp_path):
    from test_architecture_fitness import DEBTS, RATCHET, _fixture

    _fixture(tmp_path)
    old = "scripts/eval_m3_old.py"
    new = "scripts/eval_m3_new.py"
    ratchet = dict.fromkeys(DEBTS, [])
    (tmp_path / old).write_text("", encoding="utf-8")
    ratchet["scripts_eval"] = [old]
    (tmp_path / RATCHET).write_text(json.dumps(ratchet), encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "--", RATCHET], cwd=tmp_path, check=True)
    # 只创建测试基线树，直接用 Git 对象对照登记表。
    base = subprocess.check_output(["git", "write-tree"], cwd=tmp_path, text=True).strip()
    (tmp_path / old).unlink()
    ratchet["scripts_eval"] = []
    (tmp_path / RATCHET).write_text(json.dumps(ratchet), encoding="utf-8")
    proc = run(tmp_path, "--strict", "--base", base)
    assert proc.returncode == 0, proc.stderr.decode()

    (tmp_path / new).write_text("", encoding="utf-8")
    ratchet["scripts_eval"] = [new]
    (tmp_path / RATCHET).write_text(json.dumps(ratchet), encoding="utf-8")
    proc = run(tmp_path, "--strict", "--base", base)
    assert proc.returncode == 1
    data = json.loads(proc.stdout)
    assert data["debt_by_kind"]["scripts_eval"] == {"actual": 1, "registered": 1, "retired": []}
    assert data["gate_errors"] == [f"new registered debt scripts_eval: {new}"]
