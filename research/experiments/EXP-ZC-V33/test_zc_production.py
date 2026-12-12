"""独立参考必须允许空白，首票回放只取单选与双选。"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from audit_zc_production import summarize, z


def test_references_and_flags():
    ps=[(.66,.22,.12), (.52,.38,.1), None, (.55,.23,.22)]
    flags=[["防平"],[],[],[]]
    plan={"selected_indices":[0,1,3],"slips":[{"selections":[["3"],["3","1","0"],["3"]]}]}
    assert z.zc_references(ps,plan,flags,"A")==[["3"],[],[],["3"]]
    assert z.zc_references(ps,plan,flags,"E")==[[],["3","1"],[],[]]
    assert z.zc_references(ps,plan,flags,"C")==[["3"],[],[],[]]
    assert z.zc_references(ps,plan,flags,"2x3")==[["3","1"],["3","1"],[],["3","1"]]
    assert summarize([[],[False],[True,False]]) == (3,2,3,1,33.33,1.0,1,50.0,1,1)


def test_defend_and_reference_limits():
    from audit_zc_flags import defend, references
    ps = [(.65,.22,.13)]*9
    flags = [["Elo实力偏虚","平赔悄然压低","低大小球闷战(<=2.25)"]]+[[]]*8
    rows = [[["3"]]+[["3","1"]]*8 for _ in range(2)]
    changed = defend(rows,ps,flags,"D")
    assert rows[0][0]==["3"] and sum("1" in row[0] for row in changed)==1
    from math import prod
    assert sum(prod(map(len,row)) for row in changed)<=512
    plan = dict(selected_indices=list(range(9)),slips=[dict(selections=rows[0])])
    refs = dict(references(ps,plan,flags))
    assert refs["warn3"][0]==["3","1"] and refs["A"][0]==["3"]
    assert sum(bool(v) for v in refs["2x5"])==5 and not any(refs["pair0.9"])


def test_bonus_cannot_replace_base_prize():
    from audit_zc_flags import settle_dual_ledger_issue
    # 第 25169 期的历史汇总只保留了加奖，基础奖仍以奖级明细为准。
    issue = dict(draw_num="25169", rj9_amount=1585, prize_list_json=[
        dict(group="1010", awardType=0, stakeAmount="4,317", stakeCount="3,785"),
        dict(group="1010", awardType=1, stakeAmount="1,585", stakeCount="3,785")])
    result = settle_dual_ledger_issue(issue,918,rj9_hits=1)
    assert result["shadow_payout_yuan"] == 4317
    assert 4315 < result["diluted_payout_yuan"] < 4317
