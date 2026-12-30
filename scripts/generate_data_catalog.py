#!/usr/bin/env python3
"""扫描本地未入库数据库、超大 CSV 与 .npz 检查点，生成 docs/数据表结构与样本全览.md。

供 GitHub 与线上 ChatGPT 实时查看未上传大表的表结构、行数、字段分布和样例，
内置按文件大小与修改时间的增量缓存（存于 .git/data_catalog_cache.json），
大表未变动时毫秒级跳过且不改写文件时间戳，不会产生多余 Git diff。
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import random
import sqlite3
from typing import Any, Iterable

def _get_numpy():
    """按需延迟导入 numpy，避免命中增量缓存时白耗启动时间。"""
    try:
        import numpy as np  # type: ignore
        return np
    except ImportError:  # pragma: no cover
        return None


def _get_pandas():
    """按需延迟导入 pandas，避免命中增量缓存时白耗启动时间。"""
    try:
        import pandas as pd  # type: ignore
        return pd
    except ImportError:  # pragma: no cover
        return None


DEFAULT_OUTPUT = Path("docs/数据表结构与样本全览.md")
CACHE_SCHEMA_VERSION = 3

# 明确排除在 Git 之外的核心大文件（始终纳入扫描）
KNOWN_LARGE_TARGETS = [
    "data/europe_football.sqlite3",
    "data/jingcai_lottery.sqlite3",
    "research/experiments/EXP-V31-WAVE2-BASELINE/outputs/audit_tables/settlement_diff.csv",
    "research/experiments/EXP-P7-05_derived_star_eval/reprice_rows.csv",
    "research/experiments/EXP-JC-v1/outputs/parlays_ledger.csv",
]

MAX_UNIQUE_TRACK = 50_000
RESERVOIR_SIZE = 20_000
SAMPLE_CELL_MAX_CHARS = 80
SQLITE_PROFILE_LIMIT = 20_000


def _fmt_size_mb(size_bytes: int) -> str:
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _fmt_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")


def _fmt_num(val: float) -> str:
    if math.isnan(val) or math.isinf(val):
        return str(val)
    if abs(val) >= 1e6 or (0 < abs(val) < 1e-4):
        return f"{val:.4g}"
    if float(val).is_integer():
        return f"{int(val):,}"
    return f"{val:,.4f}".rstrip("0").rstrip(".")


def _truncate_text(value: Any, max_chars: int) -> str:
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").strip()
    if len(text) > max_chars:
        return text[: max_chars - 1] + "…"
    return text


def _escape_md_cell(value: Any, max_chars: int | None = None) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("\r", " ").strip()
    if max_chars is not None and len(text) > max_chars:
        text = text[: max_chars - 1] + "…"
    return text.replace("|", "\\|")


def _md_table(
    headers: list[str],
    rows: list[list[Any]],
    max_cell_chars: int | None = None,
) -> str:
    if not headers:
        return "_（无列）_"
    header_line = "| " + " | ".join(_escape_md_cell(h) for h in headers) + " |"
    sep_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = [
        "| " + " | ".join(_escape_md_cell(cell, max_chars=max_cell_chars) for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _is_null(raw: Any) -> bool:
    if raw is None:
        return True
    if isinstance(raw, float) and math.isnan(raw):
        return True
    if isinstance(raw, str):
        return raw.strip().lower() in {"", "null", "none", "nan", "na", "n/a"}
    return False


def _try_float(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        f = float(raw)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        f = float(s)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except ValueError:
        return None


def _looks_like_date_col(col_name: str) -> bool:
    lower = col_name.lower()
    keywords = ("date", "time", "timestamp", "kickoff", "utc", "dt", "created", "updated")
    return any(k in lower for k in keywords)


def _file_fingerprint(path: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """用文件体积与纳秒级修改时间作为增量缓存指纹（WAL 库同时纳入 -wal 指纹）。"""
    st = path.stat()
    fp: dict[str, Any] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if path.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
        wal = Path(str(path) + "-wal")
        if wal.is_file():
            wst = wal.stat()
            fp["wal_size"] = wst.st_size
            fp["wal_mtime_ns"] = wst.st_mtime_ns
    if extra:
        fp.update(extra)
    return fp


def _resolve_cache_path(repo_root: Path, out_file: Path) -> Path:
    git_dir = repo_root / ".git"
    if git_dir.is_dir():
        return git_dir / "data_catalog_cache.json"
    return out_file.with_suffix(".cache.json")


def _load_cache(cache_path: Path) -> dict[str, Any]:
    if not cache_path.is_file():
        return {"version": CACHE_SCHEMA_VERSION, "entries": {}}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if data.get("version") != CACHE_SCHEMA_VERSION or not isinstance(data.get("entries"), dict):
            return {"version": CACHE_SCHEMA_VERSION, "entries": {}}
        return data
    except (OSError, json.JSONDecodeError):
        return {"version": CACHE_SCHEMA_VERSION, "entries": {}}


def _save_cache(cache_path: Path, cache: dict[str, Any]) -> None:
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


class ColumnStats:
    """流式单遍列统计器（内存有界，作为纯标准库回退与 SQLite 抽样统计使用）。"""

    def __init__(self, name: str, rng: random.Random) -> None:
        self.name = name
        self.rng = rng
        self.total = 0
        self.nulls = 0
        self.numeric_count = 0
        self.int_like_count = 0
        self.non_null_count = 0
        self.num_min = float("inf")
        self.num_max = float("-inf")
        self.num_sum = 0.0
        self.reservoir: list[float] = []
        self.counts: Counter[str] = Counter()
        self.unique_overflow = False
        self.min_str: str | None = None
        self.max_str: str | None = None

    def update(self, raw: Any) -> None:
        self.total += 1
        if _is_null(raw):
            self.nulls += 1
            return

        self.non_null_count += 1
        s = str(raw).strip()

        if self.min_str is None or s < self.min_str:
            self.min_str = s
        if self.max_str is None or s > self.max_str:
            self.max_str = s

        fval = _try_float(raw)
        if fval is not None:
            self.numeric_count += 1
            if float(fval).is_integer() and "." not in s and "e" not in s.lower():
                self.int_like_count += 1
            if fval < self.num_min:
                self.num_min = fval
            if fval > self.num_max:
                self.num_max = fval
            self.num_sum += fval

            if len(self.reservoir) < RESERVOIR_SIZE:
                self.reservoir.append(fval)
            else:
                j = self.rng.randrange(self.numeric_count)
                if j < RESERVOIR_SIZE:
                    self.reservoir[j] = fval

        if not self.unique_overflow:
            if s in self.counts or len(self.counts) < MAX_UNIQUE_TRACK:
                self.counts[s] += 1
            else:
                self.unique_overflow = True

    def inferred_type(self) -> str:
        if self.non_null_count == 0:
            return "empty"
        if self.numeric_count == self.non_null_count:
            return "int" if self.int_like_count == self.numeric_count else "float"
        if self.numeric_count > 0:
            return "mixed"
        if _looks_like_date_col(self.name):
            return "date/str"
        return "str"

    def summary_row(self, declared_type: str | None = None) -> list[str]:
        null_pct = (self.nulls / self.total * 100.0) if self.total else 0.0
        nunique_str = (
            f">{MAX_UNIQUE_TRACK:,}" if self.unique_overflow else f"{len(self.counts):,}"
        )
        dtype = declared_type or self.inferred_type()

        if self.non_null_count == 0:
            dist = "全为空值"
        elif self.numeric_count == self.non_null_count:
            sorted_res = sorted(self.reservoir)
            p25 = _quantile(sorted_res, 0.25)
            p50 = _quantile(sorted_res, 0.50)
            p75 = _quantile(sorted_res, 0.75)
            mean = self.num_sum / self.numeric_count
            dist = (
                f"min={_fmt_num(self.num_min)}, p25={_fmt_num(p25)}, "
                f"med={_fmt_num(p50)}, mean={_fmt_num(mean)}, "
                f"p75={_fmt_num(p75)}, max={_fmt_num(self.num_max)}"
            )
        elif _looks_like_date_col(self.name) and self.min_str and self.max_str:
            dist = f"范围: {_truncate_text(self.min_str, 32)} ~ {_truncate_text(self.max_str, 32)}"
        else:
            top_items = self.counts.most_common(5)
            parts = []
            for val, cnt in top_items:
                pct = cnt / self.non_null_count * 100.0
                label = _truncate_text(val, 28).replace("`", "'")
                parts.append(f"`{label}` ({pct:.1f}%)")
            prefix = "Top值(抽样): " if self.unique_overflow else "Top值: "
            dist = prefix + ", ".join(parts)

        return [f"`{self.name}`", dtype, f"{null_pct:.1f}%", nunique_str, dist]


def discover_targets(
    repo_root: Path,
    min_csv_mb: float = 10.0,
    extra_paths: Iterable[str] = (),
) -> tuple[list[Path], list[Path], list[Path]]:
    """发现需要建档的非空 SQLite 库、大体积 CSV（>=min_csv_mb）与 .npz 检查点。"""
    repo_root = repo_root.resolve()
    # 允许整个资产根挂到外部磁盘，但不沿单文件链接越出授权目录。
    roots = [(repo_root / name).resolve() for name in ("data", "research", "output", "artifacts")]
    targets: dict[Path, Path] = {}  # 物理文件去重，展示/缓存用仓库内的逻辑路径

    skip_dirs = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "_pytest_tmp"}

    def _is_skipped(p: Path) -> bool:
        return any(part in skip_dirs for part in p.parts)

    def _add(p: Path) -> None:
        if not p.is_relative_to(repo_root) or ".." in p.parts or _is_skipped(p):
            return
        if p.suffix.lower() not in {".db", ".sqlite", ".sqlite3", ".csv", ".npz"} or not p.is_file():
            return
        real = p.resolve()
        if not (real.is_relative_to(repo_root) or any(real.is_relative_to(root) for root in roots)):
            return
        if _is_skipped(real) or not real.stat().st_size:
            return
        # 两个入口指向同一文件时选字典序较小的路径（artifacts 优先于 output）。
        targets[real] = min(p, targets.get(real, p))

    # 1. 已知核心大文件与显式补充路径
    for rel in [*KNOWN_LARGE_TARGETS, *extra_paths]:
        candidate = (repo_root / rel) if not Path(rel).is_absolute() else Path(rel)
        _add(candidate)

    # 2. 定向扫描 data/、research/、output/、artifacts/ 中的大文件，避免遍历无关缓存目录
    min_csv_bytes = int(min_csv_mb * 1024 * 1024)
    data_dir = repo_root / "data"
    if data_dir.is_dir():
        for p in data_dir.iterdir():
            if p.is_file() and p.suffix.lower() in {".db", ".sqlite", ".sqlite3"}:
                _add(p)

    for folder_name in ("research", "output", "artifacts"):
        base = repo_root / folder_name
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or _is_skipped(p):
                continue
            suffix = p.suffix.lower()
            if suffix == ".npz" and folder_name == "research":
                _add(p)
            elif suffix == ".csv" and p.stat().st_size >= min_csv_bytes:
                _add(p)

    paths = sorted(targets.values())
    return (
        [p for p in paths if p.suffix.lower() in {".db", ".sqlite", ".sqlite3"}],
        [p for p in paths if p.suffix.lower() == ".csv"],
        [p for p in paths if p.suffix.lower() == ".npz"],
    )


def _profile_csv_pandas(
    csv_path: Path,
    repo_root: Path,
    sample_rows: int = 5,
) -> tuple[dict[str, Any], str]:
    """使用 pandas 向量化统计大体积 CSV。"""
    pd = _get_pandas()
    np = _get_numpy()
    assert pd is not None
    rel_path = csv_path.relative_to(repo_root).as_posix()
    size_bytes = csv_path.stat().st_size

    df = pd.read_csv(csv_path, low_memory=False)
    row_count = len(df)
    headers = [str(c) for c in df.columns]

    schema_rows: list[list[str]] = []
    date_spans: list[str] = []

    for col in headers:
        s = df[col]
        null_cnt = int(s.isna().sum())
        non_null = s.dropna()
        null_pct = (null_cnt / row_count * 100.0) if row_count else 0.0
        nunique = int(non_null.nunique())

        if len(non_null) == 0:
            dtype_str = "empty"
            dist = "全为空值"
        elif pd.api.types.is_bool_dtype(s):
            dtype_str = "bool"
            vc = non_null.value_counts().head(5)
            dist = "Top值: " + ", ".join(
                f"`{k}` ({v / len(non_null) * 100.0:.1f}%)" for k, v in vc.items()
            )
        elif pd.api.types.is_numeric_dtype(s):
            dtype_str = "int" if pd.api.types.is_integer_dtype(s) else "float"
            arr = non_null.to_numpy(dtype=float, copy=False)
            finite = arr[np.isfinite(arr)] if np is not None else arr
            if len(finite) == 0:
                dist = "无有限数值"
            else:
                q25, q50, q75 = (
                    (float(x) for x in np.quantile(finite, [0.25, 0.50, 0.75]))
                    if np is not None
                    else (
                        float(non_null.quantile(0.25)),
                        float(non_null.quantile(0.50)),
                        float(non_null.quantile(0.75)),
                    )
                )
                dist = (
                    f"min={_fmt_num(float(finite.min()))}, p25={_fmt_num(q25)}, "
                    f"med={_fmt_num(q50)}, mean={_fmt_num(float(finite.mean()))}, "
                    f"p75={_fmt_num(q75)}, max={_fmt_num(float(finite.max()))}"
                )
        else:
            str_s = non_null.astype(str).str.strip()
            if _looks_like_date_col(col):
                dtype_str = "date/str"
                min_v, max_v = str_s.min(), str_s.max()
                dist = f"范围: {_truncate_text(min_v, 32)} ~ {_truncate_text(max_v, 32)}"
                date_spans.append(f"`{col}`: {min_v} ~ {max_v}")
            else:
                dtype_str = "str"
                vc = str_s.value_counts().head(5)
                parts = [
                    f"`{_truncate_text(k, 28).replace('`', chr(39))}` ({v / len(str_s) * 100.0:.1f}%)"
                    for k, v in vc.items()
                ]
                dist = "Top值: " + ", ".join(parts)

        schema_rows.append([f"`{col}`", dtype_str, f"{null_pct:.1f}%", f"{nunique:,}", dist])

    head_rows = [list(row) for row in df.head(sample_rows).itertuples(index=False, name=None)]

    lines = [
        f"### `{rel_path}`",
        "",
        f"- **文件大小**：{_fmt_size_mb(size_bytes)} | **行数**：{row_count:,} | **列数**：{len(headers)} | **更新时间**：{_fmt_mtime(csv_path)}",
    ]
    if date_spans:
        lines.append(f"- **时间跨度**：{'；'.join(date_spans[:3])}")

    lines.extend([
        "",
        _md_table(["列名", "推断类型", "缺失率", "唯一值数", "分布 / Top 值"], schema_rows),
        "",
        f"**前 {len(head_rows)} 行样例**",
        "",
        _md_table(headers, head_rows, max_cell_chars=SAMPLE_CELL_MAX_CHARS) if head_rows else "_（空文件）_",
        "",
    ])

    meta = {
        "path": rel_path,
        "kind": "CSV",
        "size": _fmt_size_mb(size_bytes),
        "summary": f"{row_count:,} 行 × {len(headers)} 列",
        "mtime": _fmt_mtime(csv_path),
    }
    return meta, "\n".join(lines)


def _profile_csv_stdlib(
    csv_path: Path,
    repo_root: Path,
    sample_rows: int = 5,
) -> tuple[dict[str, Any], str]:
    """无 pandas 时的流式标准库 CSV 统计回退。"""
    rel_path = csv_path.relative_to(repo_root).as_posix()
    size_bytes = csv_path.stat().st_size
    rng = random.Random(42)

    headers: list[str] = []
    stats: list[ColumnStats] = []
    head_rows: list[list[str]] = []
    row_count = 0

    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.reader(f)
        try:
            headers = next(reader)
        except StopIteration:
            headers = []

        stats = [ColumnStats(h, rng) for h in headers]
        num_cols = len(headers)

        for row in reader:
            row_count += 1
            if len(row) < num_cols:
                row = row + [""] * (num_cols - len(row))
            elif len(row) > num_cols:
                row = row[:num_cols]

            for idx, val in enumerate(row):
                stats[idx].update(val)

            if len(head_rows) < sample_rows:
                head_rows.append(row)

    date_spans = [
        f"`{st.name}`: {st.min_str} ~ {st.max_str}"
        for st in stats
        if _looks_like_date_col(st.name) and st.min_str and st.max_str
    ]

    lines = [
        f"### `{rel_path}`",
        "",
        f"- **文件大小**：{_fmt_size_mb(size_bytes)} | **行数**：{row_count:,} | **列数**：{len(headers)} | **更新时间**：{_fmt_mtime(csv_path)}",
    ]
    if date_spans:
        lines.append(f"- **时间跨度**：{'；'.join(date_spans[:3])}")

    lines.extend([
        "",
        _md_table(
            ["列名", "推断类型", "缺失率", "唯一值数", "分布 / Top 值"],
            [st.summary_row() for st in stats],
        ),
        "",
        f"**前 {len(head_rows)} 行样例**",
        "",
        _md_table(headers, head_rows, max_cell_chars=SAMPLE_CELL_MAX_CHARS) if head_rows else "_（空文件）_",
        "",
    ])

    meta = {
        "path": rel_path,
        "kind": "CSV",
        "size": _fmt_size_mb(size_bytes),
        "summary": f"{row_count:,} 行 × {len(headers)} 列",
        "mtime": _fmt_mtime(csv_path),
    }
    return meta, "\n".join(lines)


def profile_csv(
    csv_path: Path,
    repo_root: Path,
    sample_rows: int = 5,
) -> tuple[dict[str, Any], str]:
    if _get_pandas() is not None:
        try:
            return _profile_csv_pandas(csv_path, repo_root, sample_rows=sample_rows)
        except Exception:
            pass
    return _profile_csv_stdlib(csv_path, repo_root, sample_rows=sample_rows)


def profile_sqlite(
    db_path: Path,
    repo_root: Path,
    sample_rows: int = 5,
    max_profile_rows_per_table: int = SQLITE_PROFILE_LIMIT,
) -> tuple[dict[str, Any], str]:
    """严格只读扫描 SQLite 数据库的表结构、精确行数、抽样分布与前 N 行样例。"""
    rel_path = db_path.relative_to(repo_root).as_posix()
    size_bytes = db_path.stat().st_size
    rng = random.Random(42)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        objects = cur.execute(
            """
            SELECT type, name, sql
            FROM sqlite_master
            WHERE type IN ('table', 'view')
              AND name NOT LIKE 'sqlite_%'
            ORDER BY type, name
            """
        ).fetchall()

        table_summaries: list[list[str]] = []
        detail_blocks: list[str] = []
        total_rows_all = 0

        for obj_type, name, ddl in objects:
            quoted_name = '"' + name.replace('"', '""') + '"'
            row_count = cur.execute(f"SELECT COUNT(*) FROM {quoted_name}").fetchone()[0]
            if obj_type == "table":
                total_rows_all += row_count

            pragma_rows = cur.execute(f"PRAGMA table_info({quoted_name})").fetchall()
            col_names = [r[1] for r in pragma_rows]
            col_types = [r[2] or "ANY" for r in pragma_rows]
            pk_cols = [r[1] for r in pragma_rows if r[5]]

            table_summaries.append([
                f"`{name}`",
                obj_type,
                f"{row_count:,}",
                str(len(col_names)),
                ", ".join(f"`{c}`" for c in pk_cols) if pk_cols else "-",
            ])

            stats = [ColumnStats(c, rng) for c in col_names]
            head_rows: list[list[Any]] = []
            sampled_note = ""
            if row_count <= max_profile_rows_per_table:
                query = f"SELECT * FROM {quoted_name}"
            else:
                query = f"SELECT * FROM {quoted_name} LIMIT {max_profile_rows_per_table}"
                sampled_note = f"（分布基于前 {max_profile_rows_per_table:,} 行抽样，总行数为精确值）"

            for idx, row in enumerate(cur.execute(query)):
                if idx < sample_rows:
                    head_rows.append(list(row))
                for c_idx, val in enumerate(row):
                    if c_idx < len(stats):
                        stats[c_idx].update(val)

            schema_rows = [
                st.summary_row(declared_type=col_types[i])
                for i, st in enumerate(stats)
            ]

            block = [
                f"#### 表 `{name}`（{obj_type}，{row_count:,} 行）{sampled_note}",
                "",
            ]
            if ddl:
                block.extend(["```sql", ddl.strip(), "```", ""])
            block.extend([
                _md_table(["列名", "SQLite类型", "缺失率", "唯一值数", "分布 / Top 值"], schema_rows),
                "",
                f"**前 {len(head_rows)} 行样例**",
                "",
                _md_table(col_names, head_rows, max_cell_chars=SAMPLE_CELL_MAX_CHARS) if head_rows else "_（空表）_",
                "",
            ])
            detail_blocks.append("\n".join(block))
    finally:
        conn.close()

    lines = [
        f"### `{rel_path}`",
        "",
        f"- **文件大小**：{_fmt_size_mb(size_bytes)} | **表/视图数**：{len(objects)} | **总行数(表)**：{total_rows_all:,} | **更新时间**：{_fmt_mtime(db_path)}",
        "",
        _md_table(["表/视图名", "类型", "行数", "列数", "主键"], table_summaries),
        "",
        *detail_blocks,
    ]

    meta = {
        "path": rel_path,
        "kind": "SQLite DB",
        "size": _fmt_size_mb(size_bytes),
        "summary": f"{len(objects)} 张表/视图，共 {total_rows_all:,} 行",
        "mtime": _fmt_mtime(db_path),
    }
    return meta, "\n".join(lines)


def profile_npz_single(npz_path: Path, repo_root: Path) -> tuple[dict[str, Any], list[str]]:
    """提取 .npz 模型权重归档的数组键名、形状、类型与数值范围。"""
    rel_path = npz_path.relative_to(repo_root).as_posix()
    size_bytes = npz_path.stat().st_size
    mtime = _fmt_mtime(npz_path)

    np = _get_numpy()
    if np is None:
        detail = "未安装 numpy，跳过数组详情"
        key_summary = "未解析"
    else:
        try:
            with np.load(npz_path, allow_pickle=False) as data:
                parts = []
                for key in data.files:
                    arr = data[key]
                    shape_str = "x".join(str(d) for d in arr.shape) if arr.shape else "scalar"
                    stat_part = ""
                    if np.issubdtype(arr.dtype, np.number) and arr.size > 0:
                        nan_cnt = int(np.isnan(arr).sum()) if np.issubdtype(arr.dtype, np.floating) else 0
                        finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
                        if finite.size > 0:
                            stat_part = f" [{_fmt_num(float(finite.min()))}, {_fmt_num(float(finite.max()))}]"
                        if nan_cnt:
                            stat_part += f" nan={nan_cnt}"
                    parts.append(f"`{key}`: {arr.dtype}({shape_str}){stat_part}")
                detail = "; ".join(parts) if parts else "空归档"
                key_summary = f"{len(data.files)} 个数组"
        except Exception as exc:  # pragma: no cover
            detail = f"读取失败: {exc}"
            key_summary = "读取失败"

    meta = {
        "path": rel_path,
        "kind": "NPZ Checkpoint",
        "size": _fmt_size_mb(size_bytes),
        "summary": key_summary,
        "mtime": mtime,
    }
    row = [f"`{rel_path}`", _fmt_size_mb(size_bytes), mtime, detail]
    return meta, row


def update_data_catalog(
    repo_root: str | Path = ".",
    output_path: str | Path = DEFAULT_OUTPUT,
    min_csv_mb: float = 10.0,
    sample_rows: int = 5,
    extra_paths: Iterable[str] = (),
    force: bool = False,
) -> tuple[Path, dict[str, int]]:
    """增量扫描本地大表并写入 docs/generated/data_catalog.md。"""
    root = Path(repo_root).resolve()
    out_file = (root / output_path) if not Path(output_path).is_absolute() else Path(output_path)

    cache_path = _resolve_cache_path(root, out_file)
    cache = {"version": CACHE_SCHEMA_VERSION, "entries": {}} if force else _load_cache(cache_path)
    entries: dict[str, Any] = cache["entries"]

    db_paths, csv_paths, npz_paths = discover_targets(
        root, min_csv_mb=min_csv_mb, extra_paths=extra_paths
    )
    all_targets = [*db_paths, *csv_paths, *npz_paths]
    all_target_keys = sorted(p.relative_to(root).as_posix() for p in all_targets)

    # 所有目标文件指纹均未变化且输出文件存在时，直接跳过写入（零 diff）
    if not force and out_file.is_file() and cache.get("target_keys") == all_target_keys:
        if all(
            entries.get(p.relative_to(root).as_posix(), {}).get("fp")
            == _file_fingerprint(p, {"sample_rows": sample_rows})
            for p in all_targets
        ):
            return out_file, {"scanned": 0, "cached": len(all_target_keys), "written": 0}

    overview_metas: list[dict[str, Any]] = []
    db_sections: list[str] = []
    csv_sections: list[str] = []
    npz_rows: list[list[str]] = []
    scanned = 0
    cached = 0

    for db in db_paths:
        rel = db.relative_to(root).as_posix()
        fp = _file_fingerprint(db, {"sample_rows": sample_rows})
        hit = entries.get(rel)
        if not force and hit and hit.get("fp") == fp:
            meta, sec = hit["meta"], hit["section"]
            cached += 1
        else:
            meta, sec = profile_sqlite(db, root, sample_rows=sample_rows)
            entries[rel] = {"fp": fp, "meta": meta, "section": sec}
            scanned += 1
        overview_metas.append(meta)
        db_sections.append(sec)

    for csv_p in csv_paths:
        rel = csv_p.relative_to(root).as_posix()
        fp = _file_fingerprint(csv_p, {"sample_rows": sample_rows})
        hit = entries.get(rel)
        if not force and hit and hit.get("fp") == fp:
            meta, sec = hit["meta"], hit["section"]
            cached += 1
        else:
            meta, sec = profile_csv(csv_p, root, sample_rows=sample_rows)
            entries[rel] = {"fp": fp, "meta": meta, "section": sec}
            scanned += 1
        overview_metas.append(meta)
        csv_sections.append(sec)

    for npz_p in npz_paths:
        rel = npz_p.relative_to(root).as_posix()
        fp = _file_fingerprint(npz_p, {"sample_rows": sample_rows})
        hit = entries.get(rel)
        if not force and hit and hit.get("fp") == fp:
            meta, row = hit["meta"], hit["row"]
            cached += 1
        else:
            meta, row = profile_npz_single(npz_p, root)
            entries[rel] = {"fp": fp, "meta": meta, "row": row}
            scanned += 1
        overview_metas.append(meta)
        npz_rows.append(row)

    valid_keys = set(all_target_keys)
    for stale_key in [k for k in entries if k not in valid_keys]:
        entries.pop(stale_key, None)

    cache["target_keys"] = all_target_keys
    _save_cache(cache_path, cache)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    doc_lines: list[str] = [
        "# 数据表结构与样本全览",
        "",
        (
            f"本文件由 `scripts/generate_data_catalog.py` 自动生成（最近更新：`{now_str}`，请勿手工修改），"
            "汇总本地未入库的 SQLite 数据库、大体积 CSV 与模型检查点的表结构、行数、字段分布和前 5 行样例。"
            "数据防泄漏口径与采集命令见 [数据口径与运行手册](数据口径与运行手册.md)，"
            "异常与例外见 [数据已知事实与例外台账](数据已知事实与例外台账.md)，"
            "模型特征定义见 [特征中文辞典](generated/feature_dictionary.md)，"
            "当前线上状态见 [V4 HANDOFF](nextgen/HANDOFF.md)。"
        ),
        "",
        "## 概览清单（未入库的本地大文件）",
        "",
    ]

    if overview_metas:
        doc_lines.append(
            _md_table(
                ["路径", "类型", "体积", "规模摘要", "最后修改"],
                [
                    [f"`{m['path']}`", m["kind"], m["size"], m["summary"], m["mtime"]]
                    for m in overview_metas
                ],
            )
        )
    else:
        doc_lines.append("_未发现符合条件的大文件或数据库。_")
    doc_lines.append("")

    if db_sections:
        doc_lines.extend(["## 1. SQLite 数据库详情", "", *db_sections])

    if csv_sections:
        doc_lines.extend(["## 2. 大体积 CSV 文件详情", "", *csv_sections])

    if npz_rows:
        doc_lines.extend([
            "## 3. 模型权重 / Checkpoint（.npz）详情",
            "",
            _md_table(["文件路径", "大小", "更新时间", "内部数组 (key: dtype(shape) [min, max])"], npz_rows),
            "",
        ])

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(doc_lines).rstrip() + "\n", encoding="utf-8", newline="\n")
    return out_file, {"scanned": scanned, "cached": cached, "written": 1}


def safe_update_data_catalog(**kwargs: Any) -> Path | None:
    """管道或实验脚本末尾的安全调用入口，异常时仅告警不中断主流程。"""
    try:
        out_file, stats = update_data_catalog(**kwargs)
        if stats["written"]:
            print(
                f"[DATA_CATALOG] 已刷新 {out_file} "
                f"（新扫描={stats['scanned']}，命中缓存={stats['cached']}）",
                flush=True,
            )
        else:
            print(f"[DATA_CATALOG] 数据未变动，跳过刷新（命中缓存={stats['cached']}）", flush=True)
        return out_file
    except Exception as exc:
        print(f"[DATA_CATALOG] 警告：刷新跳过（{exc}）", flush=True)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成本地大文件与数据库元数据主文档 docs/数据表结构与样本全览.md")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]), help="仓库根目录")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出 Markdown 相对路径")
    parser.add_argument("--min-csv-mb", type=float, default=10.0, help="自动扫描 CSV 体积阈值（MB）")
    parser.add_argument("--sample-rows", type=int, default=5, help="每张表展示前 N 行样例")
    parser.add_argument("--extra", nargs="*", default=[], help="额外强制纳入扫描的相对路径")
    parser.add_argument("--force", action="store_true", help="忽略增量缓存，强制全量重扫")
    args = parser.parse_args(argv)

    out_file, stats = update_data_catalog(
        repo_root=args.repo_root,
        output_path=args.output,
        min_csv_mb=args.min_csv_mb,
        sample_rows=args.sample_rows,
        extra_paths=args.extra,
        force=args.force,
    )
    if stats["written"]:
        print(
            f"[DATA_CATALOG] 已更新：{out_file} "
            f"（新扫描={stats['scanned']}，命中缓存={stats['cached']}）",
            flush=True,
        )
    else:
        print(f"[DATA_CATALOG] 已是最新：{out_file}（命中缓存={stats['cached']}，跳过写入）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
