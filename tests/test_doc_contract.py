"""文档链接、中文文档命名与流水线 CLI 契约防漂移测试。"""
import csv
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from app import run_pipeline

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
    '研究发现与模型全景.md',
    '模型实验冠军总榜.md',
    '线上运维与排障手册.md',
}
EXPECTED_ARCHIVED_DOCS = {
    '交接历史日志_2026-12-08至12-14.md',
}
OLD_V2_MODEL_IDS = (
    'big5.closing_proxy.multi.v23_clean-v2.3.0',
    'big5.closing_proxy.multi.v24_clean-v2.4.0',
)


def _strip_code_fences(text: str) -> str:
    return re.sub(r'```[\s\S]*?```', '', text)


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
    targets = [ROOT / 'HANDOFF.md', *sorted((ROOT / 'docs').glob('*.md'))]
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
        ROOT / 'docs' / 'nextgen' / 'HANDOFF.md',
        ROOT / 'docs' / 'nextgen' / 'ARCHITECTURE.md',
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
            archive_fallback = (ROOT / 'docs' / rel_path).resolve() if 'archive' in md_file.parts else None
            if not resolved.exists() and not (archive_fallback and archive_fallback.exists()):
                broken.append(f'{md_file.relative_to(ROOT)} -> {raw_target}')
    assert not broken, f'存在失效的本地文档链接：{broken}'


def test_run_pipeline_steps_scripts_and_cli_flags_exist():
    # 校验 STEPS、FULL_SUPPORTED 与 --with-coaches-tm 引用的脚本和 CLI 参数真实存在
    checked_pairs = [(script, list(extra)) for _, script, extra in run_pipeline.STEPS]
    assert ('app/predictions.py', ['--settle-v2']) in checked_pairs
    checked_pairs.append(('ingest/sync_coaches_tm.py', ['--refresh']))
    checked_pairs.append(('ingest/sync_football_data_history.py', ['--no-cache-reuse']))
    for script in run_pipeline.FULL_SUPPORTED:
        checked_pairs.append((script, ['--full']))

    for script, args in checked_pairs:
        script_path = CODE_DIR / script
        assert script_path.is_file(), f'run_pipeline.py 引用的脚本不存在: {script}'
        source = script_path.read_text(encoding='utf-8')
        for flag in args:
            assert flag in source, f'{script} 中未找到 run_pipeline.py 传入的参数 {flag}'


def test_operations_and_readme_referenced_entrypoints_exist():
    doc_files = [
        ROOT / 'README.md',
        ROOT / 'HANDOFF.md',
        *sorted((ROOT / 'docs').glob('*.md')),
        *((ROOT / 'docs' / 'generated').glob('*.md') if (ROOT / 'docs' / 'generated').exists() else ()),
    ]
    script_re = re.compile(r'(?:code/(?:(?:core|ingest|export|app)/)?|model/(?:(?:core|features|pipelines|experiments|registry)/)?|scripts/)[A-Za-z0-9_]+\.(?:py|ps1)')
    module_re = re.compile(r'model\.(?:features|pipelines|experiments|core|configs)\.[A-Za-z0-9_]+')

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    missing_scripts = []
    missing_modules = []
    for doc in doc_files:
        text = doc.read_text(encoding='utf-8')
        for rel_script in sorted(set(script_re.findall(text))):
            if not (ROOT / rel_script).is_file():
                missing_scripts.append(f'{doc.relative_to(ROOT)} -> {rel_script}')
        for mod_name in sorted(set(module_re.findall(text))):
            if importlib.util.find_spec(mod_name) is None:
                missing_modules.append(f'{doc.relative_to(ROOT)} -> {mod_name}')

    assert not missing_scripts, f'文档引用了不存在的脚本：{missing_scripts}'
    assert not missing_modules, f'文档引用了不存在的模块：{missing_modules}'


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
