import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from ingest import sync_betarchives as sync


def test_sync_betarchives_imports_without_playwright(monkeypatch):
    monkeypatch.setitem(sys.modules, 'playwright', None)
    monkeypatch.setitem(sys.modules, 'playwright.sync_api', None)
    reloaded = importlib.reload(sync)
    assert hasattr(reloaded, 'fill')


def test_pick_line_prefers_main_then_balanced_odds():
    balanced = [(9.5, 0, 'over', 2.02), (9.5, 0, 'under', 1.77),
                (10.0, 0, 'over', 1.90), (10.0, 0, 'under', 1.90)]
    assert sync.pick_line(balanced) == 10.0
    main_marked = [(9.5, 1, 'over', 2.02), (9.5, 1, 'under', 1.77),
                   (10.0, 0, 'over', 1.90), (10.0, 0, 'under', 1.90)]
    assert sync.pick_line(main_marked) == 9.5
    assert sync.pick_line([]) is None


def test_team_names_resolve_through_shared_alias_table():
    assert sync.same_team('Wolves', 'Wolverhampton')
    assert sync.same_team('Sheff Utd', 'Sheffield United')
    assert sync.team_key('Bristol City') == sync.team_key('bristol city')
    assert not sync.same_team('安道尔', '安道尔FC')


def test_format_line_keeps_project_style():
    assert sync.format_line(-1.5) == '-1.5'
    assert sync.format_line(10.0) == '10'


def test_fill_row_fills_empty_columns_and_derived_team_lines():
    row = {
        '主让角': '', '全场角大小': '', '半场角大小': '', '主让牌': '', '全场牌大小': '',
        '主队角大小*': '', '客队角大小*': '', '主队牌大小*': '', '客队牌大小*': '',
        '半场主让角*': '', '半场主队角大小*': '', '半场客队角大小*': '',
    }
    entry = {'lines': {'corner_asian': -1.5, 'corners': 9.5, 'ht_corners': 4.5, 'card_asian': 0.0, 'cards': 4.0}}
    assert sync.fill_row(row, entry) is True
    assert row['主让角'] == '-1.5'
    assert row['全场角大小'] == '9.5'
    assert row['主队角大小*'] == '5.50'
    assert row['客队角大小*'] == '4.00'
