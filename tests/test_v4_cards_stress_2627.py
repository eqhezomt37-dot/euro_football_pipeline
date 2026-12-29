"""零拟合/合成质量门禁。禁止通过训练或开放季决定配方。"""
import json
import numpy as np
import pandas as pd
import pytest

from scripts import v4_cards_stress_2627 as r, v4_cards_strict_scores as strict
from scripts import v4_cards_stress_head as head


def test_integer_splits_require_unique_exact_solution():
    assert r.integer_split(636,"20.3% / 43.7% / 36.0%")==[129,278,229]
    assert r.integer_split(3000,"50.0% / 25.0% / 25.0%")==[None]*3
    assert r.integer_split(0,"— / — / —")==[0,0,0]


def test_no_training_on_wrong_file(tmp_path,monkeypatch):
    f=tmp_path/"same_name.parquet";f.write_bytes(b"wrong source")
    monkeypatch.setattr(head,"PACK",f)
    with pytest.raises(ValueError,match="SHA"):head.freeze_card(tmp_path/"new")
    assert not (tmp_path/"new").exists()


def test_repeated_freeze_rejected_before_retraining(tmp_path,monkeypatch):
    # 已存在空目录也拒收，不得在最终落盘时才发现而重复训练。
    existing=tmp_path/"existing";existing.mkdir()
    monkeypatch.setattr(head,"PACK",tmp_path/"does_not_exist")
    with pytest.raises(ValueError,match="禁止重复拟合"):head.freeze_card(existing)


def test_rows_bind_each_feature_value_and_availability():
    f=pd.DataFrame(dict(decision_at=["2026-08-01T11:00:00Z"],foo=[1.0],bar=[np.nan]),index=[5])
    e=pd.DataFrame(dict(row_no=[5,5],feature=["bar","foo"],source_id=["b","a"],
                        available_at=["2026-08-01T10:59:59Z"]*2,value=[np.nan,1.0]))
    strict.verified_rows(f,e,["foo","bar"])
    for invalid in [e.iloc[:1],pd.concat([e,e.iloc[:1]]),e.assign(value=[0.,1.]),
                    e.assign(available_at=["2026-08-01T11:00:01Z"]*2),e.assign(source_id=["","x"])]:
        with pytest.raises(ValueError):strict.verified_rows(f,invalid,["foo","bar"])


def test_real_maturity_includes_revision_not_just_kickoff_floor():
    f=pd.DataFrame(dict(kickoff_utc=["2026-08-15T12:00:00Z"],actual_end_at=["2026-08-15T14:02:00Z"],
            first_available_at=["2026-08-15T14:18:00Z"],revision_available_at=["2026-08-16T05:00:00Z"],maturity_source_id=["receipt"]))
    assert strict.maturity(f).iloc[0]==pd.Timestamp("2026-08-16T05:00:00Z")
    with pytest.raises(ValueError):strict.maturity(f.assign(actual_end_at=None))
    with pytest.raises(ValueError):strict.maturity(f.assign(revision_available_at="2026-08-15T14:01:00Z"))


def test_frozen_prior_equivalence_without_any_real_fit():
    # 合成、只验证存档标准化与合法五态投影，不学习暴露季。
    f=pd.DataFrame({"kind":["total","total"],"side":["over","under"],"line":[2.,2.],"is_star":[0,0],
                    "x":[np.nan,2.],**{c:[v,v] for c,v in zip(head.b4.MP,[.4,0.,.2,0.,.4])}})
    coeff=np.zeros((2,5));coeff[0,4]=.1
    params=dict(mean=np.array([1.]),fill=np.array([1.]),scale=np.array([2.]),coef=coeff)
    p=head.predict_prior(f,["x"],params)
    assert p.shape==(2,5) and np.allclose(p.sum(1),1)
    assert not p[:,[1,3]].any() and p[1,-1]>p[0,-1]


def test_contract_never_reports_missing_stress_as_zero():
    sk=("observed_only",.76,3,r.a.X)
    base={"方案 / 版本":"老牌头","注数":3,"纯 unit":1.5,"实水 PnL":.6,"实水回撤":1., "实际 ROI":20.,
      "不败率":70.,"去走胜率":60.,"球 / 角 / 牌占比":"0.0% / 0.0% / 100.0%","最长连黑单":1,"最长连亏日":1}
    by={s:dict(base,**{"注数":1,"纯 unit":.5}) for s in r.DEV}
    dev=pd.DataFrame(dict(season=r.DEV,match_id=np.array([3000000000,3000000001,3000000002],np.int64),price_origin=["observed"]*3))
    df,years,extra=r.tables(dev,None,{sk:{"main":base,"season":by}}, {})
    assert df.shape==(1,15) and df["均水"].isna().all()
    assert df[r.NEW[-1]].iat[0].startswith("待核") and df[r.NEW[4]].iat[0]=="+0.5 / +0.5 / +0.5"
    assert pd.isna(years.iloc[-1]["出单数"]) and pd.isna(years.iloc[-1]["有效场次"])
    assert years.iloc[0]["牌单数"]==1
