"""C 类健康趋势，无行数上限；--strict 只由同一份 A/B 门禁决定退出码。"""
import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tokenize

CORE = {"infrastructure", "dataprep", "prediction", "products", "bases", "verification", "release"}
PRODUCTION = {"code", "model", "web_studio"}
LIMITATION = "仅统计静态 import；不覆盖动态 import、subprocess、运行时 sys.path 或外部消费者。"


def inventory(root):
    # Git 工作树包含新增未忽略文件，不读取本地未入库的数据包；排除已删除路径与符号链接。
    if (root / ".git").exists():
        data = subprocess.check_output(
            ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
        )
        paths = (Path(os.fsdecode(name)) for name in set(data.split(b"\0")) if name)
    else:
        def walk():
            for parent, dirs, names in os.walk(root):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {
                    "__pycache__", "venv", "node_modules", "artifacts", "output"
                } or d == ".github"]
                yield from ((Path(parent) / name).relative_to(root) for name in names)
        paths = walk()
    return sorted(p for p in paths if not (root / p).is_symlink() and (root / p).is_file())


def local_fanout(source, path, known):
    """仓内静态模块去重计数：from x import y 若 y 是模块则数 x.y，否则数 x。"""
    current = ".".join(path.with_suffix("").parts).removesuffix(".__init__")
    package = current if path.name == "__init__.py" else current.rpartition(".")[0]
    deps = set()
    for node in ast.walk(ast.parse(source, filename=path.as_posix())):
        if isinstance(node, ast.Import):
            deps.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = package.split(".")[:len(package.split(".")) - node.level + 1] if node.level else []
            base = ".".join(filter(None, (*prefix, node.module)))
            for alias in node.names:
                child = ".".join(filter(None, (base, alias.name)))
                deps.add(child if child in known else base)
    return len((deps & known) - {current})


def report(root, out=None):
    # 固定加载本工具配套的门禁，不执行 --root 指向的任意被扫描仓库代码。
    fitness = Path(__file__).resolve().parents[1] / "tests/test_architecture_fitness.py"
    gate = runpy.run_path(str(fitness))["inspect_fitness"](root)
    files = [p for p in inventory(root) if out is None or root / p != out]
    py = [p for p in files if p.suffix == ".py"]
    known = {".".join(p.with_suffix("").parts).removesuffix(".__init__") for p in py}
    dirs = Counter(p.parts[0] if len(p.parts) > 1 else "." for p in files)
    loc = dict.fromkeys(("core", "production", "scripts", "legacy", "research", "tests", "other"), 0)
    sizes, fanout = {}, {}
    for p in py:
        top = p.parts[0]
        group = ("core" if top in CORE or p.as_posix() == "football_cli.py" else
                 "production" if top in PRODUCTION else top if top in loc else "other")
        with tokenize.open(root / p) as f:
            source = f.read()
        n = len(source.splitlines())  # 物理行，包括注释与空行，不把 LOC 当质量门槛。
        loc[group] += n
        sizes[p.as_posix()] = n
        fanout[p.as_posix()] = local_fanout(source, p, known)

    def top10(values, metric):
        return [{"path": p, metric: n} for p, n in sorted(values.items(), key=lambda kv: (-kv[1], kv[0]))[:10]]

    debt = {k: {"actual": len(a), "registered": len(gate["registered"][k]),
                "retired": gate["retired"][k]} for k, a in gate["actual"].items()}
    return {
        "files_by_top_dir": dict(sorted(dirs.items())), "python_loc": loc,
        "test_files": sum(p.parts[0] == "tests" and
                          (p.name.startswith("test_") or p.name.endswith("_test.py")) for p in py),
        "test_tree_loc": loc["tests"], "markdown_files": sum(p.suffix.lower() == ".md" for p in files),
        "largest_python_files": top10(sizes, "loc"), "static_local_fanout": top10(fanout, "modules"),
        "m3_entrypoints": {k: debt[k]["actual"] for k in ("scripts_train", "scripts_eval")},
        "debt_by_kind": debt, "gate_errors": gate["errors"], "limitations": LIMITATION,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)
    out = args.json_out.resolve() if args.json_out else None
    result = report(args.root.resolve(), out)
    data = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if out is None:
        sys.stdout.buffer.write(data.encode("utf-8-sig"))
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(data, encoding="utf-8-sig")
    debt = result["debt_by_kind"]
    print("架构趋势 | Python 行数:", result["python_loc"], "| 测试文件:", result["test_files"],
          "| Markdown:", result["markdown_files"], "| 债务 实际/登记:",
          ", ".join(f"{k}={v['actual']}/{v['registered']}" for k, v in debt.items()),
          "| A/B 违规:", len(result["gate_errors"]), file=sys.stderr)
    for error in result["gate_errors"]:
        print(error, file=sys.stderr)
    print(result["limitations"], file=sys.stderr)
    return int(args.strict and bool(result["gate_errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
