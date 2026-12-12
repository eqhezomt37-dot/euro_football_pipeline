import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'code'))
from core.settlement import settle, settle_corner_handicap, settle_theoretical, theoretical_team_lines


def test_integer_and_half_lines():
    assert settle(10,10,'over')=='走盘'
    assert settle(11,10,'over')=='全赢'
    assert settle(9,10,'under')=='全赢'
    assert settle(10,9.5,'under')=='全输'

def test_quarter_lines():
    assert settle(10,9.75,'over')=='半赢'
    assert settle(10,10.25,'over')=='半输'
    assert settle(10,9.75,'under')=='半输'
    assert settle(10,10.25,'under')=='半赢'
    assert settle(0,0.25,'under')=='半赢'

def test_corner_handicap_opposite_sides():
    assert settle_corner_handicap(7,4,-2,'home')=='全赢'
    assert settle_corner_handicap(7,4,-2,'away')=='全输'
    assert settle_corner_handicap(7,5,-2,'home')=='走盘'
    assert settle_corner_handicap(7,5,-2.25,'home')=='半输'
    assert settle_corner_handicap(7,5,-2.25,'away')=='半赢'

def test_implied_team_not_actual_bookmaker_line():
    assert theoretical_team_lines(10,-2)==(6,4)
    assert theoretical_team_lines(9,-1.5)==(5.5,3.5)
    assert theoretical_team_lines(9.5,1)==(4.5,5)
    assert theoretical_team_lines(10,0)==(5,5)
    assert theoretical_team_lines(9.5,0)==(5,4.5)
    assert theoretical_team_lines(9.25,0)==(None,None)
    assert theoretical_team_lines(10,None)==(None,None)
    assert theoretical_team_lines(None,-0.5)==(None,None)
    assert theoretical_team_lines(2.75, -0.5, quarter=True) == (1.75, 1)
    assert theoretical_team_lines(1.25, -0.25, quarter=True) == (0.75, 0.5)

def test_nonstandard_eighth_theoretical_threshold():
    assert theoretical_team_lines(9.75,-0.5) == (None,None)
    assert settle_theoretical(5,5.125,'over')=='全输'
    assert settle_theoretical(6,5.125,'over')=='全赢'
    assert settle_theoretical(5,5.125,'under')=='全赢'
    assert settle_theoretical(10,9.75,'over')=='半赢'
