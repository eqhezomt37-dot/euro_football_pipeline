"""V4 快速工程门禁：只读源码、极小内存样例，不读生产库或模型。"""
import ast
from datetime import datetime, timezone
from pathlib import Path

import pytest

from test_v4_m1_static_contracts import scan_source

ROOT = Path(__file__).resolve().parents[1]
IDS = {"match_id", "fixture_id"}


def _source(path):
    return (ROOT / path).read_text(encoding="utf-8-sig")


def _function(path, name):
    return next(n for n in ast.walk(ast.parse(_source(path)))
                if isinstance(n, ast.FunctionDef) and n.name == name)


def _uri_concat_ro(call):
    # 已有扫描器接受 f-string；Path.as_uri() + 固定 mode=ro 也是可证实只读。
    uri = next((k.value for k in call.keywords if k.arg == "uri"), None)
    db = next((k.value for k in call.keywords if k.arg == "database"),
              call.args[0] if call.args else None)
    return (isinstance(uri, ast.Constant) and uri.value is True and isinstance(db, ast.BinOp)
            and isinstance(db.op, ast.Add) and isinstance(db.right, ast.Constant)
            and db.right.value == "?mode=ro" and isinstance(db.left, ast.Call)
            and isinstance(db.left.func, ast.Attribute) and db.left.func.attr == "as_uri")


def _qualified_calls(source):
    """解析常见直接 import/alias；不把注释、字符串、仅导入当真实调用。"""
    tree = ast.parse(source) if isinstance(source,str) else source
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            aliases.update({x.asname or x.name: f"{node.module}.{x.name}" for x in node.names})
        elif isinstance(node, ast.Import):
            aliases.update({x.asname or x.name.split(".")[0]: x.name if x.asname else x.name.split(".")[0]
                            for x in node.names})
    def dotted(node):
        if isinstance(node,ast.Name):
            return node.id
        if isinstance(node,ast.Attribute):
            base=dotted(node.value)
            return base+"."+node.attr if base else ""
        return ""
    for call in ast.walk(tree):
        if isinstance(call, ast.Call):
            parts = dotted(call.func).split(".", 1)
            name = aliases.get(parts[0], parts[0]) + ("." + parts[1] if len(parts) > 1 else "")
            yield call, name, aliases


def _id_native_lines(source):
    """仅当数据确为 ID 值或明确写入 ID 列才拦截，布尔掩码/分箱不在此列。"""
    tree = ast.parse(source) if isinstance(source,str) else source
    def id_value(node, aliases):
        if isinstance(node, ast.Name):
            return node.id in IDS | aliases
        if isinstance(node, ast.Attribute):
            return node.attr in IDS
        if isinstance(node, ast.Subscript):
            key = node.slice.elts[-1] if isinstance(node.slice, ast.Tuple) else node.slice
            return isinstance(key, ast.Constant) and key.value in IDS
        return False
    def narrow(value):
        return value is not None and ast.unparse(value).replace('"', "'") in (
            "int", "'int'", "np.int32", "numpy.int32", "'int32'", "np.uint32", "numpy.uint32", "'uint32'")
    # 常见安全的 int64/float 不需做名称流；仅对可能窄化的调用做作用域跟踪。
    candidates={}
    for call in ast.walk(tree):
        if not isinstance(call,ast.Call):
            continue
        dtype=next((k.value for k in call.keywords if k.arg=="dtype"),None)
        cast=isinstance(call.func,ast.Attribute) and call.func.attr=="astype"
        if cast and call.args:
            dtype=call.args[0]
        if narrow(dtype) or isinstance(dtype,ast.Dict) and any(narrow(v) for v in dtype.values):
            candidates[id(call)]=(dtype,cast)
    if not candidates:
        return []
    violations = []
    def scope(root):
        nodes = []
        def collect(n):
            if n is not root and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scope(n)
                return
            nodes.append(n)
            for child in ast.iter_child_nodes(n):
                collect(child)
        collect(root)
        aliases, targets, at_call = set(), set(), {}
        for node in nodes:
            if id(node) in candidates:
                at_call.setdefault(id(node),frozenset(aliases))
            if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
                continue
            for rhs in ast.walk(node.value):
                if id(rhs) in candidates:
                    at_call[id(rhs)] = frozenset(aliases)
            names = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(id_value(t, set()) for t in names):
                targets.update(id(c) for c in ast.walk(node.value) if id(c) in candidates)
            for t in names:
                if isinstance(t, ast.Name):
                    if id_value(node.value, aliases):
                        aliases.add(t.id)
                    else:
                        aliases.discard(t.id)
        for call in nodes:
            if id(call) not in candidates:
                continue
            dtype,cast=candidates[id(call)]
            if isinstance(dtype, ast.Dict):
                bad=any(k is not None and isinstance(k,ast.Constant) and k.value in IDS and narrow(v)
                        for k,v in zip(dtype.keys,dtype.values))
            else:
                data=call.func.value if cast else (call.args[0] if call.args else None)
                bad=narrow(dtype) and (id(call) in targets or id_value(data,at_call[id(call)]))
            if bad:
                violations.append((call.lineno,"ID_NARROW_INT"))
    scope(tree)
    return violations


def _red_lines(source):
    tree=ast.parse(source)
    connections = [call for call, name, _ in _qualified_calls(tree) if name=="sqlite3.connect"]
    ro_lines = {c.lineno for c in connections if _uri_concat_ro(c)}
    unsafe = {c.lineno for c in connections if not _uri_concat_ro(c)}
    # 复用老静态扫描的只读源规则，但没有 connect 的模块无需重复扫描全文件。
    errors = [(line,code) for line,code in scan_source(source)
              if code=="SQLITE_NOT_READONLY" and line not in ro_lines - unsafe] if connections else []
    return errors + _id_native_lines(tree)


def _cross_clock(source):
    bad = []
    early_only = {
        "ingest.sync_odds_history_5dollar.load_cutoff_market_quotes",
        "model.features.early1900_builder._opening_source",
        "model.features.early1900_builder.build_early1900_dataset",
    }
    for call, name, aliases in _qualified_calls(source):
        if name in early_only:
            bad.append(call.lineno)
        elif name == "core.unified_quotes.read_quotes":
            mode = next((k.value for k in call.keywords if k.arg == "mode"), None)
            proxy = next((k.value for k in call.keywords if k.arg == "allow_open_proxy"), None)
            if (mode is None or isinstance(mode, ast.Constant) and mode.value == "early_1900"
                    or isinstance(mode, ast.Name) and aliases.get(mode.id) == "core.unified_quotes.EARLY"
                    or isinstance(proxy, ast.Constant) and proxy.value is True):
                bad.append(call.lineno)
    return bad


def test_v4_entry_static_red_lines():
    # 现有 M1 扫描覆盖新核心层，这里补实际 V4 适配器、执行脚本。
    # 旧 V3.4 共享文件不是整文件新合同；仅检查其明确新增/接线的函数。
    files = [*(ROOT / "scripts").glob("v4_*.py"), *(ROOT / "code/app").glob("v4_*.py"),
             ROOT / "code/core/unified_quotes.py", ROOT / "model/features/v4_missing_contract.py"]
    sources = [(p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8-sig")) for p in files]
    for path, name in (("model/features/early1900_builder.py", "_opening_source"),
                       ("model/features/early1900_builder.py", "build_early1900_dataset")):
        sources.append((path + "::" + name, ast.unparse(_function(path, name))))
    assert not [(p, line, code) for p, source in sources for line, code in _red_lines(source)]


def test_live_callers_cannot_reuse_default_early_helper():
    paths = [p for p in (ROOT / "scripts").glob("v4_*.py")
             if p.stem.startswith(("v4_live_", "v4_true_t20_", "v4_t20_"))]
    # 原始临场采集与 live replay 入口；混合 Early/Live 与显式审计工具不按文件名泛杀。
    paths.append(ROOT / "code/app/v4_raw_wave.py")
    assert not [(p.relative_to(ROOT).as_posix(), line)
                for p in paths for line in _cross_clock(p.read_text(encoding="utf-8-sig"))]
    # T20 适配器必须走统一入口且显式路由，不能退回旧固定 19:00 取价。
    adapter = _function("scripts/v4_t20_quote_source.py", "read_quotes")
    assert any(isinstance(n, ast.Call) and any(k.arg == "mode" and
               isinstance(k.value, ast.Name) and k.value.id == "T20" for k in n.keywords)
               for n in ast.walk(adapter))


def test_static_detectors_positive_and_negative_controls():
    assert _red_lines("df['match_id'].astype(int)")
    assert _red_lines("df['fixture_id'] = np.asarray(values, dtype=int)")
    assert not _red_lines("df.match_id.astype(np.int64)\nbins.astype(int)\nint(fid)")
    assert not _red_lines("df.astype({'match_id':'int64','bucket':int})")
    assert _red_lines("x=df.match_id\nx.astype(int)")
    assert not _red_lines("x=bins\nx.astype(int)\nx=df.match_id")
    assert _red_lines("x=df.match_id\nx.astype(int)\nx=bins")
    assert _red_lines("df.match_id.astype(np.int32)")
    assert not _red_lines("flag=df.match_id.gt(0)\nflag.astype(int)")
    assert not _red_lines("df['bucket']=df.fixture_id.gt(0).astype(int)")
    assert not _red_lines("sqlite3.connect(Path(path).as_uri()+'?mode=ro',uri=True)")
    assert _red_lines("sqlite3.connect(Path(path).as_uri()+'?mode=rw',uri=True)")
    assert _red_lines("sqlite3.connect(Path(path).as_uri()+'?mode=ro',uri=False)")
    old = "from ingest.sync_odds_history_5dollar import load_cutoff_market_quotes as load\n"
    assert not _cross_clock(old)
    assert _cross_clock(old + "load(conn, ids)")
    new = "from core.unified_quotes import read_quotes as load, EARLY as E, T20\n"
    assert _cross_clock(new + "load(conn,cuts)")
    assert _cross_clock(new + "load(conn,cuts,mode=E)")
    assert _cross_clock(new + "load(conn,cuts,mode=T20,allow_open_proxy=True)")
    assert not _cross_clock(new + "load(conn,cuts,mode=T20)")


def test_proxy_defaults_and_actual_release_gate():
    import numpy as np
    import pandas as pd
    from verification import live_cutover as v

    for path, name in (("code/core/unified_quotes.py", "read_quotes"),
                       ("model/features/early1900_builder.py", "_opening_source"),
                       ("model/features/early1900_builder.py", "build_early1900_dataset")):
        args = _function(path, name).args
        defaults = dict(zip((a.arg for a in args.kwonlyargs), args.kw_defaults))
        default = defaults["allow_open_proxy"]
        assert isinstance(default, ast.Constant) and default.value is False
        if name=="read_quotes":
            assert defaults["mode"] is None  # 必传，不靠文件名猜默认时钟
    # 完整可过验签前置结构；仅替换报价来源。不能误把 mirror helper 拒绝当正式入口拒绝。
    at = "2026-11-05T12:00:00Z"
    row = dict(match_id=np.int64(2**32-1), fixture_id=np.int64(2**32-1), opportunity_key="g/over",
               market_key="goal_line", mcat="goal", kind="total", side_tag="over", is_star=0,
               price_origin="observed", line=2.5, hk_odds=.9, referee_valid="1", decision_at=at,
               kickoff_utc="2026-11-05T12:20:00Z", x=np.float64(0),
               **dict(zip(v.PRIOR, [.5, 0., 0., 0., .5])))
    bundle = {"columns": ["x"], "schema": {"feature_schema":[["x","float64"]],
                                           "missing_and_cold_start":{"missing":"native_nan"}},
              "cfg":{"selection":{"mode":"live_wave"}}, "release":"gate-fixture"}
    def verify(origin):
        r = dict(row, price_origin=origin)
        proof = {f"{int(r['match_id'])}/{r['opportunity_key']}":
                 {k: {"source_id":"fixture", "available_at":at, "value":x} for k,x in r.items()}}
        return v.validate_wave(pd.DataFrame([r]),proof,bundle,at)
    assert verify("observed").iloc[0].model_recipe_id == "gate-fixture"
    with pytest.raises(ValueError, match="quote origin mismatch"):
        verify("open_proxy")


def test_all_56_features_share_versioned_missing_contract():
    import numpy as np
    import pandas as pd
    from model.features.v4_missing_contract import feature_columns, finish_rows, TAG, NATIVE_NULLS

    cols = {track: feature_columns(track) for track in ("early", "live")}
    assert (len(cols["early"]), len(cols["live"]), len(set(cols["early"]) | set(cols["live"]))) == (43,54,56)
    for track, names in cols.items():
        # 每列均过缺证/零值/实测值；掩码明确、物理不适用项不造未知值。
        masks = dict(has_pitch_mask=1, has_ev11_mask=1, referee_valid="1", mcat="card")
        if track == "live":
            masks["has_live_xi_mask"] = 1
        zero = dict.fromkeys(names, 0.)
        real = {name:float(i+1) for i,name in enumerate(names)}
        empty = dict.fromkeys(names, np.nan)
        source = pd.DataFrame([{**zero, **masks}, {**real, **masks},
                               {**empty, **masks, "referee_valid":"0", "has_pitch_mask":0, "mcat":"goal",
                                **({"has_live_xi_mask":0} if track=="live" else {})}])
        result = finish_rows(source, track)
        assert result[TAG].eq(NATIVE_NULLS).all()
        np.testing.assert_array_equal(result.loc[0,list(names)].to_numpy(float), np.zeros(len(names)))
        np.testing.assert_array_equal(result.loc[1,list(names)].to_numpy(float), list(real.values()))
        structural = {"card_ref_inter", "card_clash_edge"}
        assert result.loc[2,list(structural)].eq(0).all()
        assert result.loc[2,[n for n in names if n not in structural]].isna().all()
        for name in names:
            with pytest.raises(ValueError,match="missing feature/source columns"):
                finish_rows(source.drop(columns=name),track)
    # 钉住真实离线、线上 opt-in 都走同一最终门禁；仅尺寸/数值合成相等不算接线一致。
    for path, name in (("model/features/early1900_builder.py","build_early1900_dataset"),
                       ("scripts/v4_true_t20_rebuild.py","finalize"),
                       ("model/features/v4_missing_contract.py","build_online")):
        assert any(isinstance(n,ast.Call) and ast.unparse(n.func) == "finish_rows"
                   for n in ast.walk(_function(path,name))), (path,name)


def test_exposed_date_cannot_be_relabelled_and_new_runner_checks_sources():
    from dataprep.clock import guard_research_season

    date = datetime(2026,7,1,tzinfo=timezone.utc)
    for role in ("fit","train","calibrate","select_params","tune","promote"):
        with pytest.raises(ValueError,match="stress-only"):
            guard_research_season(role=role,season="2025-26",fixture_at=date)
    guard_research_season(role="read_only_stress",season="2026-27",fixture_at=date)
    # 新 6 窗训练器必须在 worker 装载后、训练前调用实际 Dev 源检查；
    # 禁止仅靠目录名 dev/签名文件名证明 26/27 未进入训练。
    worker = _function("scripts/v4_true_t20_six.py","worker")
    calls = [ast.unparse(n.func) for n in ast.walk(worker) if isinstance(n,ast.Call)]
    assert "d.c.valid_source" in calls
    outer = _function("scripts/v4_early_dual_devonly.py","load")
    assert any(isinstance(n,ast.Call) and ast.unparse(n.func)=="strict_early" for n in ast.walk(outer))


def test_clock_smoke_uses_true_t20_quote_distribution():
    import json
    import sqlite3
    from datetime import timedelta
    from statistics import median
    from contextlib import closing
    from core.unified_quotes import read_quotes, T20
    from scripts.v4_t20_quote_source import read_quotes as replay

    ko = datetime(2025,10,1,15,tzinfo=timezone.utc)
    ids = [2**32-2,2**32-1]
    cuts = {fid:ko-timedelta(minutes=20) for fid in ids}
    early = ko.replace(hour=11)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table fixture_odds_history(fixture_id integer,market text,bookmaker text,ticks_json text,is_complete int,fetched_at text)")
        for fid,age in zip(ids,(21,45)):
            ticks = [dict(recorded_at=t.isoformat(),line=2.5,over=1.9,under=1.95)
                     for t in (early,ko-timedelta(minutes=age),ko-timedelta(minutes=19))]
            db.execute("insert into fixture_odds_history values(?,'goalline','bet365',?,1,null)",
                       (fid,json.dumps(ticks)))
        db.execute("pragma query_only=1")
        q,stats,_ = read_quotes(db,cuts,mode=T20)
        actual, same_stats,_ = replay(db,cuts)
    times=[q[f]["goal_line"].recorded_at for f in ids]
    assert [actual[f]["goal_line"][0] for f in ids]==times
    assert same_stats==stats and stats["erroneous_early_locks"]==0
    assert sum(t==early for t in times)==0
    assert median((ko-t).total_seconds()/60 for t in times)==33
    assert all(q[f]["goal_line"].price_kind=="observed" and t<=cuts[f] for f,t in zip(ids,times))


def test_pytest_no_cache_and_threads(request):
    import os
    import sys
    assert sys.dont_write_bytecode
    assert not request.config.pluginmanager.hasplugin("cacheprovider")
    assert all(os.environ.get(v)=="1" for v in (
        "OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"))


def test_no_hardlocked_pip_versions_in_resume_identity():
    # 跨平台（本机/Colab/Kaggle）断点续跑验签禁止硬锁本地 pip 库版本号，库版本仅允许记在 audit_env 备查。
    tree = ast.parse((ROOT/"scripts/v4_t20_card_window_and_51f.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "worker":
            for call in ast.walk(node):
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "version":
                    raise AssertionError("worker() identity must not hardlock pip library versions")
