"""退役运行器的可迁移契约：时间、权重、空列和精确 ID。"""
from datetime import datetime, timezone, timedelta
import numpy as np
import pytest

from dataprep.clock import guard_research_season
from legacy.m3_schedule_utils import effective_sample_size, exponential_weights, retrain_schedule, eligible_train_ids


def test_exponential_weights_and_ess_match_contract():
    got = exponential_weights(np.array([0., 180., 360.]), 180)
    np.testing.assert_allclose(got, [1., .5, .25])
    assert effective_sample_size(np.array([1., 1., 1.])) == 3.
    np.testing.assert_allclose(effective_sample_size(got), (1.75 ** 2) / 1.3125)



@pytest.mark.parametrize("cadence,starts", [(1,[1,2,3]),(2,[1,3]),(3,[1])])
def test_cadence_and_mature_ids(cadence,starts):
    d=lambda m:datetime(2024,m,1,tzinfo=timezone.utc)
    windows=retrain_schedule(d(1),d(4),history_start=d(1)-timedelta(days=365),cadence_months=cadence)
    assert [w.eval_start.month for w in windows] == starts
    for window in windows:
        before=window.eval_start-timedelta(hours=12)
        ids=eligible_train_ids(window, np.array([2**32+5,2**32+6,2**32+7],dtype=np.int64),
                               [before,before,window.eval_start],[before,window.eval_start,window.eval_start])
        assert ids.dtype == np.int64 and ids.tolist()==[2**32+5]
        with pytest.raises(ValueError):
            guard_research_season(role="train",season="26/27",fixture_at=before)


def test_all_empty_fit_feature_cannot_be_learned_from_validation():
    from prediction.model_adapters import LogisticAdapter
    # 新模型桥拒收全空列，绝不偷用验证集列值补齐。
    with pytest.raises(ValueError):
        LogisticAdapter().fit([[1.0,np.nan],[3.0,np.nan]], [0,1], [1.,1.], seed=37)
