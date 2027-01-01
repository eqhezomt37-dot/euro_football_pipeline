"""文档链接、中文文档命名与机器视图契约防漂移测试。"""
import csv
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD_ENGLISH_DOC_NAMES = (
    'ROADMAP_CN.md',
    'OPERATIONS_CN.md',
    'SOURCES_CN.md',
    'BIG5_EXPERIMENT_REPORT_CN.md',
    'ARCHITECTURE_REFACTOR_PLAN_CN.md',
)

EXPECTED_CN_DOCS = {
    '外庄欧让与双平赔率推算规范.md',
    '数据口径与运行手册.md',
    '数据已知事实与例外台账.md',
    '数据表结构与样本全览.md',
    '模型评估与实验规范.md',
    '线上运维与排障手册.md',
}
EXPECTED_ARCHIVED_DOCS = {
    'HANDOFF_v34_legacy.md',
    '模型实验冠军总榜.md',
    '研究发现与模型全景.md',
    '交接历史日志_2026-12-08至12-14.md',
}
OLD_V2_MODEL_IDS = (
    'big5.closing_proxy.multi.v23_clean-v2.3.0',
    'big5.closing_proxy.multi.v24_clean-v2.4.0',
)


def _strip_code_fences(text: str) -> str:
    lines, fence = [], ''
    for line in text.splitlines(keepends=True):
        marker = re.match(r' {0,3}(`{3,}|~{3,})(.*)', line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ''
        elif marker:
            fence = marker[1]
        else:
            lines.append(line)
    return ''.join(lines)


def test_docs_directory_uses_chinese_names_only():
    docs_dir = ROOT / 'docs'
    actual = {p.name for p in docs_dir.glob('*.md')}
    # 强制一个方向只保留一份现役主文档，避免碎片化重复。
    assert actual == EXPECTED_CN_DOCS
    archived = {p.name for p in (docs_dir / 'archive').glob('*.md')}
    assert EXPECTED_ARCHIVED_DOCS.issubset(archived)
    assert (docs_dir / '数据已知事实与例外台账.md').is_file()
    for old_name in OLD_ENGLISH_DOC_NAMES:
        assert not (docs_dir / old_name).exists(), f'旧英文文档名不应残留: {old_name}'


def test_active_docs_have_standard_opening_navigation_blurb():
    """每份顶层现役文档与 HANDOFF 开头标题下必须带定位说明与站内交叉导航段。"""
    targets = [ROOT / 'docs' / 'nextgen' / 'HANDOFF.md', *sorted((ROOT / 'docs').glob('*.md'))]
    link_re = re.compile(r'\[[^\]]+\]\([^)]+\.md\)')
    for doc in targets:
        lines = [line.strip() for line in doc.read_text(encoding='utf-8').splitlines()]
        non_empty = [line for line in lines if line]
        assert len(non_empty) >= 2 and non_empty[0].startswith('# '), f'{doc.relative_to(ROOT)} 缺少一级标题'
        blurb = non_empty[1]
        assert not blurb.startswith(('#', '-', '|', '```')), f'{doc.relative_to(ROOT)} 标题后缺少定位导语段'
        assert link_re.search(blurb), f'{doc.relative_to(ROOT)} 开头定位导语缺少站内交叉导航链接'


def test_no_stale_english_doc_references_in_docs_or_code():
    scan_targets = [
        ROOT / 'README.md',
        *(ROOT / 'docs').glob('*.md'),
        *(ROOT / 'code').rglob('*.py'),
    ]
    for path in scan_targets:
        text = path.read_text(encoding='utf-8')
        for old_name in OLD_ENGLISH_DOC_NAMES:
            assert old_name not in text, f'{path.relative_to(ROOT)} 仍引用旧文档名 {old_name}'


def test_markdown_local_links_resolve():
    md_files = [
        ROOT / 'README.md',
        *(ROOT / 'docs' / 'archive' / 'decisions').glob('*.md'),
        ROOT / 'docs' / 'nextgen' / 'HANDOFF.md',
        ROOT / 'docs' / 'nextgen' / 'ARCHITECTURE.md',
        ROOT / 'docs' / 'nextgen' / 'FINDINGS.md',
        ROOT / 'docs' / 'nextgen' / 'archive' / '20261230_handoff_history.md',
        ROOT / 'docs' / 'nextgen' / 'archive' / '20261222_29_m3_findings_history.md',
        *(ROOT / 'docs').glob('*.md'),
        *((ROOT / 'docs' / 'generated').glob('*.md') if (ROOT / 'docs' / 'generated').exists() else ()),
        *((ROOT / 'docs' / 'archive').glob('*.md') if (ROOT / 'docs' / 'archive').exists() else ()),
    ]
    link_pattern = re.compile(r'\[[^\]]+\]\(([^)]+)\)')
    broken = []
    for md_file in md_files:
        content = _strip_code_fences(md_file.read_text(encoding='utf-8'))
        for raw_target in link_pattern.findall(content):
            target = raw_target.strip()
            if not target or target.startswith(('http://', 'https://', '#', 'mailto:')):
                continue
            rel_path = target.split('#', 1)[0]
            if not rel_path:
                continue
            resolved = (md_file.parent / rel_path).resolve()
            # 归档文件移动后仍允许其原先指向 docs/ 同级文件的链接按旧基准解析。
            # 新归档必须按其真实文件位置解析；只对早期 docs/archive/ 旧档保留兼容。
            archive_fallback = (ROOT / 'docs' / rel_path).resolve() if 'archive' in md_file.parts and 'nextgen' not in md_file.parts else None
            if not resolved.exists() and not (archive_fallback and archive_fallback.exists()):
                broken.append(f'{md_file.relative_to(ROOT)} -> {raw_target}')
            elif resolved.name == '20261222_29_m3_findings_history.md' and '#' in target:
                # 当前发现的精确历史段指针采用显式 HTML 锚点，不能只验证文件存在。
                anchor = target.split('#', 1)[1]
                if f'<a id="{anchor}"></a>' not in resolved.read_text(encoding='utf-8'):
                    broken.append(f'{md_file.relative_to(ROOT)} -> {raw_target}')
    assert not broken, f'存在失效的本地文档链接：{broken}'


def test_research_ledger_csv_schema_and_enums():
    """机械校验真实 research/ledger.csv 的列数完整性与 conclusion_status 合法枚举，杜绝手工编辑写坏逗号。"""
    ledger_path = ROOT / 'research' / 'ledger.csv'
    assert ledger_path.is_file(), '缺少 research/ledger.csv'
    allowed_conclusions = {'supported', 'rejected', 'inconclusive', 'invalidated', 'descriptive_only'}
    required_v2_cols = {
        'conclusion_status', 'r5_unit', 'lane', 'data_status',
        'model_verdict', 'policy_verdict', 'production_status',
        'evidence_grade', 'hk_roi_pct', 'reviewed_at',
    }
    with ledger_path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.reader(stream))
    assert len(rows) >= 2, 'research/ledger.csv 不应为空'
    header = rows[0]
    missing_cols = sorted(required_v2_cols - set(header))
    assert not missing_cols, f'research/ledger.csv 缺少 v2 必填列：{missing_cols}'
    c_idx = header.index('conclusion_status')
    u_idx = header.index('r5_unit')
    bad_widths = [(i, len(row)) for i, row in enumerate(rows[1:], 2) if len(row) != len(header)]
    bad_enums = [(i, row[c_idx]) for i, row in enumerate(rows[1:], 2) if len(row) == len(header) and row[c_idx] not in allowed_conclusions]
    assert not bad_widths, f'research/ledger.csv 存在列数不匹配的脏行：{bad_widths}'
    assert not bad_enums, f'research/ledger.csv 存在非法 conclusion_status：{bad_enums}'
    bad_units = [
        (i, row[0], row[u_idx])
        for i, row in enumerate(rows[1:], 2)
        if len(row) == len(header) and row[u_idx].strip() and abs(float(row[u_idx])) >= 1.5
    ]
    assert not bad_units, f'research/ledger.csv 存在疑似百分比误填进 r5_unit 的行：{bad_units}'


def test_generated_docs_match_current_sources():
    result = subprocess.run(
        [sys.executable, '-B', 'code/app/sync_docs.py', '--root', str(ROOT), '--check'],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding='utf-8',
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_research_summary_links_stay_inside_project(tmp_path):
    from app.sync_docs import _render_research

    root = tmp_path / 'repo'
    (root / 'research').mkdir(parents=True)
    (root / 'research' / 'legit.md').write_text('ok', encoding='utf-8')
    outside = tmp_path / 'outside.md'
    outside.write_text('outside', encoding='utf-8')
    with (root / 'research' / 'ledger.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('experiment_id', 'summary_path'))
        writer.writerows((
            ('absolute_first', str(outside)),
            ('ok', 'research/legit.md'),
            ('absolute_later', str(outside)),
            ('escape', '../outside.md'),
            ('missing', 'research/missing.md'),
        ))
    rows = {line.split('`')[1]: line for line in _render_research(root).splitlines() if line.startswith('| `')}
    assert '[摘要](../../research/legit.md)' in rows['ok']
    for experiment in ('absolute_first', 'absolute_later', 'escape', 'missing'):
        assert rows[experiment].endswith('| 摘要缺失 |')


def test_docs_do_not_use_merged_v2_model_ids():
    for doc in (ROOT / 'docs').glob('*.md'):
        text = doc.read_text(encoding='utf-8')
        for model_id in OLD_V2_MODEL_IDS:
            assert model_id not in text, f'{doc.relative_to(ROOT)} 仍残留未拆分的模型 ID {model_id}'


NEXTGEN = ROOT / 'docs' / 'nextgen'
MAIN_DOCS = 'HANDOFF ARCHITECTURE FINDINGS'.split()


def _local_doc_links(text):
    """主文档使用行内 Markdown 链接；锚点/外链不参与本地文件核对。"""
    for raw in re.findall(r'\[[^\]\n]*\]\(\s*(<[^>\n]+>|[^\s)]+)(?:\s+["\'][^\n]*?["\'])?\s*\)', text):
        path = raw.strip('<>').split('#', 1)[0]
        if path and not path.startswith(('https://', 'http://', 'mailto:')):
            yield path


def test_nextgen_main_links():
    broken = []
    for name in MAIN_DOCS:
        doc = NEXTGEN / f'{name}.md'
        text = _strip_code_fences(doc.read_text(encoding='utf-8'))
        for path in _local_doc_links(text):
            target = (NEXTGEN / path).resolve()
            if not target.is_relative_to(ROOT) or not target.exists():
                broken.append(f'{doc.name} -> {path}')
    assert not broken, broken


def test_nextgen_retired_paths():
    for name in ('HANDOFF', 'ARCHITECTURE'):
        text = _strip_code_fences((NEXTGEN / f'{name}.md').read_text(encoding='utf-8'))
        # 固定提交的历史链接有效；“去 v4/ 外壳”是历史说明，不是本地文件引用。
        text = re.sub(r'(?:\[[^\]\n]*\]\()?https://github\.com/eqhezomt37-dot/euro_football_pipeline/blob/'
                      r'[0-9a-f]{40}/[^\s)`>]+', '', text)
        assert 'scripts/render_v4_board.py' not in text, name
        assert not re.search(r'(?<![\w/-])(?:\.\.?/)*v4/[\w.-]', text), name
        assert not any(re.match(r'^(?:\.\.?/)*v4(?:/|$)', p) for p in _local_doc_links(text)), name


def test_nextgen_architecture_code_map():
    retired = set("""
        m3_02_arch_runner m3_03_ablation_runner m3_05_expanded_and_history_runner
        m3_b1_big5_runner m3_b1_pipeline m3_b1_addons_runner m3_10_real_ticket_runner
        m3_07_09_zero_retrain_runner m3_11_finalist_freeze_runner m3_pre_freeze_controls
        m3_06_t20_runner m3_12_all20_pool_runner
    """.split())
    text = _strip_code_fences((NEXTGEN / 'ARCHITECTURE.md').read_text(encoding='utf-8'))
    modules = [(NEXTGEN / p).resolve() for p in _local_doc_links(text) if p.endswith('.py')]
    assert modules, '架构文档缺少本地代码映射'
    for module in modules:
        assert module.is_file(), module
        assert not (module.parent == ROOT / 'legacy' and module.stem in retired), module


def test_nextgen_handoff_contract():
    from bases.research_base import CONFIG_PATH
    from infrastructure.manifest import load_strict_yaml

    text = _strip_code_fences((NEXTGEN / 'HANDOFF.md').read_text(encoding='utf-8'))
    links = {(NEXTGEN / p).resolve() for p in _local_doc_links(text)}
    for ref in re.findall(r'`((?:configs/[\w./-]+|[\w.-]+)\.ya?ml)`', text):
        path = ROOT / ref if ref.startswith('configs/') else ROOT / 'configs' / ref
        assert path.is_file(), ref
        links.add(path)
    configs = {p for p in links if p.parent == ROOT / 'configs' and p.name.startswith('research_base_')}
    assert configs == {CONFIG_PATH}, f'HANDOFF 配置链接与实际入口不符: {configs}'
    cfg, _ = load_strict_yaml(CONFIG_PATH)
    assert cfg['version'] == CONFIG_PATH.stem
    for label, path in re.findall(r'\[(research_base_[\w.-]+\.yaml)\]\(([^)]+)\)', text):
        assert label == Path(path).name, (label, path)
    for name in ('test_decision_invariants.py', 'test_v4_m2_baseline_lock.py'):
        rel = f'tests/{name}'
        assert (ROOT / rel in links or f'`{rel}`' in text) and (ROOT / rel).is_file(), rel
    assert re.search(r'\bpython\s+(?:-[Bu]+\s+)*-m\s+football_cli\s+doctor\b', text)
    assert (ROOT / 'football_cli.py').is_file()
    assert re.search(r'2026-27[^。；\n]*只读压测', text), '缺少暴露季只读红线'
    assert re.search(r'active\.json[^。；\n]*冻结', text), '缺少生产指针冻结红线'
