"""C 类健康趋势，无行数上限；--strict 只由同一份 A/B 门禁决定退出码。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import sys

CORE = {"infrastructure", "dataprep", "prediction", "products", "bases", "verification", "release"}
PRODUCTION = {"code", "model", "web_studio"}
LIMITATION = "仅统计静态 import；不覆盖动态 import、subprocess、运行时 sys.path 或外部消费者。"


def report(root, out=None, *, base=None):
    # 固定加载本工具配套的门禁，不执行 --root 指向的任意被扫描仓库代码。
    fitness = Path(__file__).resolve().parents[1] / "tests/test_architecture_fitness.py"
    gate_tools = runpy.run_path(str(fitness))
    inventory = gate_tools["inventory"](root)
    files = [p for p in inventory if out is None or root / p != out]
    if not (root / ".git").exists():
        # 无 Git 的健康趋势口径沿用原有产物目录排除规则。
        files = [p for p in files if {"artifacts", "output"}.isdisjoint(p.parts[:-1])]
    py = [p for p in files if p.suffix == ".py"]
    gate = gate_tools["inspect_fitness"](root, files=inventory, health_files=py, base=base)
    dirs = Counter(p.parts[0] if len(p.parts) > 1 else "." for p in files)
    loc = dict.fromkeys(("core", "production", "scripts", "legacy", "research", "tests", "other"), 0)
    sizes, fanout = {}, {}
    for p, (n, modules) in gate["python_stats"].items():
        top = p.parts[0]
        group = ("core" if top in CORE or p.as_posix() == "football_cli.py" else
                 "production" if top in PRODUCTION else top if top in loc else "other")
        loc[group] += n
        sizes[p.as_posix()] = n
        fanout[p.as_posix()] = modules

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
    parser.add_argument("--base", help="同时对照本地 Git 基线的债务登记，例如 HEAD")
    args = parser.parse_args(argv)
    out = args.json_out.resolve() if args.json_out else None
    result = report(args.root.resolve(), out, base=args.base)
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
