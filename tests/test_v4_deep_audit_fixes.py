"""跨构建/训练入口验证：新特征源码必须逐项验签，不能靠更改清单自证。"""
import pytest

from scripts import v4_clean_rebuild_6w as clean
from scripts import v4_true_t20_rebuild as producer


FEATURE_PATHS = tuple("model/features/" + stem + ".py" for stem in (
    "water_lines", "v3_common", "v2_loaders", "v32_new_features",
    "multi_season_state", "context_align", "history_buffer", "match_spine",
))
OLD_PATHS = (
    "scripts/v4_true_t20_rebuild.py", "scripts/v4_t20_quote_source.py",
    "code/core/unified_quotes.py", "model/features/build_big5_v2.py",
    "model/features/v4_missing_contract.py",
)


@pytest.mark.parametrize("role,schema", [("dev", clean.STRICT), ("stress", clean.PROXY)])
def test_data_producer_and_consumer_require_all_feature_sources(role, schema):
    assert set(FEATURE_PATHS) <= set(producer.BUILDER_FEATURE_SOURCES)
    files = set(OLD_PATHS) | set(producer.BUILDER_FEATURE_SOURCES)
    hashes = {name: producer.sha(producer.ROOT / name) for name in files}
    good = dict(role=role, schema=schema, clock_provenance_version=2,
                wrong_1900_lock_count=0, f14_frozen_sha256=clean.F14_SHA)
    clean.validate_builder(dict(good, code_sha256=hashes), role)
    for name in FEATURE_PATHS:
        missing = {k: v for k, v in hashes.items() if k != name}
        for invalid in (missing, {**hashes, name: "0" * 64}):
            with pytest.raises(ValueError, match="底表构建源码签名"):
                clean.validate_builder(dict(good, code_sha256=invalid), role)
