"""五大临场 V4 影子特征入口。只构表、验签，绝不发单或改生产指针。"""
import pandas as pd

from model.features.v2_prematch import build_v2_prematch_rows
from model.features.v32_new_features import EVENT_EDGE_COLUMNS
from verification.v4_inference_bundle import verify_candidate_lane_stage1, verify_feature_frame_stage2


def build_live_shadow_inputs(release_path, matches, *, release_id, expected_members, selector_bytes,
                             code_commit, source_data_sha256, decision_at_utc, dynamic_causal_state,
                             realtime_decision_input, evidence, db_path, ckpt_path, kappa_profile):
    """只收独立可信的 Release 身份、原始赛前比赛和外部逐行证据。调用方显式给出水位换算口径。"""
    stage1 = verify_candidate_lane_stage1(
        release_path, release_id=release_id, lane="live", expected_members=expected_members,
        selector_bytes=selector_bytes, code_commit=code_commit, source_data_sha256=source_data_sha256,
        decision_at_utc=decision_at_utc, dynamic_causal_state=dynamic_causal_state,
        realtime_decision_input=realtime_decision_input,
    )
    at = pd.Timestamp(stage1["decision_at_utc"])
    for match in matches:
        kickoff = pd.Timestamp(match["kickoff_utc"])
        if pd.isna(kickoff) or kickoff.tz is None or at > kickoff - pd.Timedelta(minutes=20):
            raise ValueError("live Shadow requires a pre-match T-20 cutoff")
    schema = dict(stage1["model"]["feature_schema"])
    if any(schema.get(c) != "float64" for c in EVENT_EDGE_COLUMNS):
        raise ValueError("live Shadow requires three signed float64 S-tier columns")
    # 只透传验过的原始字节；不重新打开 F14 路径，不读写现役 V3.4 缓存。
    rows = build_v2_prematch_rows(
        matches, db_path=db_path, ckpt_path=ckpt_path, kappa_profile=kappa_profile,
        as_of_utc=at, track="live", feature_version="v3", use_context_cache=False,
        frozen_f14_bytes=stage1["verified_bytes"]["feature_generators"]["F14"], s_tier_dtype="float64",
    )
    if rows.empty or not set(schema).issubset(rows):
        raise ValueError("missing or empty live Shadow features")
    frame = rows.loc[:, list(schema)]
    # 不转换其他列 dtype，不拿待验表自身伪造证据。任何不符直接失败，不给推理发输入。
    receipt = verify_feature_frame_stage2(stage1, frame, evidence=evidence, decision_at_utc=decision_at_utc)
    return {"assets": stage1, "opportunities": rows, "features": frame, "feature_receipt": receipt}
