"""球队别名与人工确认球队 ID 归并回归测试。"""
from core import team_lookup
from ingest import sync_teams


def test_andorra_national_team_and_club_are_not_a_name_conflict():
    team_lookup.load_name_map()

    assert not any(key == 'andorra' for key, _, _ in team_lookup.NAME_CONFLICTS)
    assert team_lookup.translate_name('Andorra', league='欧国联') == '安道尔'
    assert team_lookup.translate_name('Andorra', league='西乙') == '安道尔FC'
    assert team_lookup.translate_name('FC Andorra') == '安道尔FC'


def test_vicenza_duplicate_id_resolves_to_primary():
    assert sync_teams.canonical_team_id('PITCH-t_0oRsTk') == 'PITCH-t_3ve04n'
    assert sync_teams.canonical_team_id('PITCH-t_3ve04n') == 'PITCH-t_3ve04n'


def test_legacy_german_teams_have_fivedollar_ids():
    assert sync_teams.LEGACY_2526_FIVEDOLLAR_LINKS == {
        'ESPN-9707': ('3873441986', 'Fortuna Dusseldorf'),
        'ESPN-9867': ('4084579503', 'SC Preussen Munster'),
    }


def test_fold_latin_person_name_and_loose_key_normalization():
    # 特殊拉丁字母折叠
    assert team_lookup.name_key('Bodø/Glimt') == team_lookup.name_key('Bodo/Glimt')
    assert team_lookup.name_key('FC Nordsjælland') == 'fcnordsjaelland'
    assert team_lookup.name_key('Preußen Münster') == 'preussenmunster'
    assert team_lookup.name_key('Jagiellonia Białystok') == 'jagielloniabialystok'

    # 人名去头衔、连字符空格统一（含同源复用验证）
    assert team_lookup.normalize_person_name('Mohammed Al-Hakim') == 'mohammed al hakim'
    assert team_lookup.normalize_person_name('Dr. Felix Brych') == 'felix brych'
    assert team_lookup.normalize_person_name('Niko Kovač Jr.') == 'niko kovac'

    # 括号缩写剥离 + 前后缀/缩写展开
    assert team_lookup.loose_key('Queens Park Rangers (QPR)') == 'queensparkrangers'
    assert team_lookup.loose_key('West Bromwich(WBA)') == 'westbromwich'
    assert team_lookup.loose_key('Oxford Utd') == team_lookup.loose_key('Oxford United')
    assert team_lookup.loose_key('Sheff Wed') == team_lookup.loose_key('Sheffield Wednesday')
    assert team_lookup.loose_key('USL Dunkerque') == team_lookup.loose_key('Dunkerque')
    assert team_lookup.loose_key('Excelsior SBV') == team_lookup.loose_key('Excelsior')


def test_pending_euro_and_de2_legacy_teams_resolved_in_reference():
    import csv
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    with (root / 'output' / '分析基础' / '球队待核对.csv').open(encoding='utf-8-sig', newline='') as f:
        assert sum(1 for _ in csv.DictReader(f)) == 0
    with (root / 'data' / 'reference' / '球队别名.csv').open(encoding='utf-8-sig', newline='') as f:
        fd_ids = {
            r['来源球队ID'] for r in csv.DictReader(f)
            if r.get('来源') == '5Dollar' and r.get('来源球队ID')
        }
    assert {'756159155', '1327225938', '2691099720', '3607554427', '4029503728'} <= fd_ids
