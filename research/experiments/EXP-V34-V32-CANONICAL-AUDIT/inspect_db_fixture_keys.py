from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "research/experiments/EXP-V34-V32-CANONICAL-AUDIT"))
from core.common import open_readonly_db
from attribute_diff import _fixture_meta

print("attribution helper:", _fixture_meta([1213069641]).to_dict("records"))

with open_readonly_db(ROOT / "data/europe_football.sqlite3") as conn:
    print("fixtures:", conn.execute("PRAGMA table_info(fixtures)").fetchall())
    print("matching primary id:", conn.execute(
        "SELECT fixture_id,league_id,season,home_id,home_team,away_id,away_team "
        "FROM fixtures WHERE CAST(fixture_id AS TEXT)=? LIMIT 3", ("1213069641",)
    ).fetchall())
    print("match-id parameter IN:", conn.execute(
        "SELECT fixture_id,league_id,season,home_id,home_team,away_id,away_team "
        "FROM fixtures WHERE fixture_id IN (?)", [1213069641]
    ).fetchall())
    print("likely crosswalk tables:", conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND "
        "(name LIKE '%fixture%' OR name LIKE '%team%') ORDER BY name"
    ).fetchall())
