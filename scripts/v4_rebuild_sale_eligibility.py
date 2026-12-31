"""七季研究母表的可售标记；不改变模型训练和概率诊断的行集。"""
from scripts.v4_cards_stress_2627 import prepare
from verification.live_cutover import card_gate


def prepare_sale_pool(frame):
    """旧 prepare 负责时钟与五态合法性，正式/烟测共用冻结 cutover 的裁判判定。"""
    out = prepare(frame)
    # 合法的五态不能覆盖来源已给的不可售。prepare 校验了全行 legal_mask > 0，并重置索引。
    if "eligible" in frame:
        out["eligible"] = frame["eligible"].to_numpy(copy=False)
    return card_gate(out)