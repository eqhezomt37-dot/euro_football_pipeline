"""特征中文辞典覆盖范围与生成内容门禁。"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.feature_catalog import FEATURE_CATALOG, format_feature_quick_card, render_feature_dictionary_md
from model.core.feature_sets import V2_1_EARLY_CLEAN_CORE, V2_4_EARLY_CLEAN_CORE, V2_LIVE_ONLY_CORE


def test_all_active_features_have_catalog_entries() -> None:
    expected = set(V2_1_EARLY_CLEAN_CORE) | set(V2_4_EARLY_CLEAN_CORE) | set(V2_LIVE_ONLY_CORE)
    assert expected <= FEATURE_CATALOG.keys()


def test_catalog_entries_have_required_chinese_metadata() -> None:
    required = ("name", "cn_name", "group", "plain_def", "formula_cn", "example_cn", "direction_and_markets", "status", "importance_note", "evidence")
    assert all(all(meta[field].strip() for field in required) for meta in FEATURE_CATALOG.values())


def test_quick_card_has_five_lines() -> None:
    assert len(format_feature_quick_card("water_edge_eff").splitlines()) == 5


def test_markdown_dictionary_matches_generated_content() -> None:
    rendered = render_feature_dictionary_md()
    assert "依赖谱系" in rendered and "适用玩法" in rendered and "特征角色" in rendered


def test_card_features_are_applicable_only_to_card_market() -> None:
    for name in ("card_clash_edge", "card_ref_inter"):
        assert name not in __import__("model.core.feature_catalog", fromlist=["_AUDIT_DEAD"])._AUDIT_DEAD
        assert FEATURE_CATALOG[name]["applicable_markets"] == ("card",)


def test_catalog_formulas_and_dependency_lineage() -> None:
    assert "缺一侧" in FEATURE_CATALOG["r3_unit_min"]["formula_cn"]
    assert "TM 伤停" in FEATURE_CATALOG["live_unexpected_out_dir"]["formula_cn"]
    assert "至少 4 场" in FEATURE_CATALOG["is_max100"]["formula_cn"]
    assert "不统一解释为正值更强" in FEATURE_CATALOG["is_max100"]["direction_and_markets"]
    for name in FEATURE_CATALOG:
        meta = FEATURE_CATALOG[name]
        assert isinstance(meta["depends_on_market"], bool)
        assert isinstance(meta["depends_on_quote"], bool)
        assert isinstance(meta["depends_on_target_line"], bool)
        assert meta["feature_role"] in {"match_state", "market_condition", "candidate_projection"}
        assert {"data_source", "timing", "missing_degradation"} <= meta["availability"].keys()
    assert FEATURE_CATALOG["season_unb_bayes"]["depends_on_market"]
    assert FEATURE_CATALOG["tgt_unit_mean"]["depends_on_market"]
    assert FEATURE_CATALOG["tgt_unit_mean"]["depends_on_target_line"]
    assert FEATURE_CATALOG["water_edge_eff"]["depends_on_quote"]
    assert FEATURE_CATALOG["ev11_rate_edge"]["depends_on_target_line"]
