from datetime import date
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from app import local_auto_refresh


def test_card_ref_block_alert_groups_and_deduplicates(tmp_path, monkeypatch):
    status = tmp_path / "run_status.json"
    sent = []
    monkeypatch.setattr(local_auto_refresh, "send_alert_email", lambda subject, body: sent.append((subject, body)) or True)
    scores = [
        {"match_id": "m1", "league": "英超", "matchup": "主队 vs 客队", "market_key": "cards_over", "card_ref_blocked": "1"},
        {"match_id": "m1", "league": "英超", "matchup": "主队 vs 客队", "market_key": "cards_under", "card_ref_blocked": "1"},
        {"match_id": "m2", "league": "西甲", "matchup": "A vs B", "market_key": "cards", "card_ref_blocked": "0"},
    ]
    local_auto_refresh._alert_card_ref_blocked(date(2026, 12, 14), "live", scores, status)
    local_auto_refresh._alert_card_ref_blocked(date(2026, 12, 14), "live", scores, status)
    assert len(sent) == 1
    assert "cards_over, cards_under" in sent[0][1]
    state = json.loads(status.read_text(encoding="utf-8"))
    assert list(state["card_ref_alerted"]) == ["2026-12-14:live:m1"]
