"""历史记忆专项的共同分母配对评估；报告描述历史对照，不选参、不晋级。"""
import argparse
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import kaggle_m3_history_runner as hist
from scripts import eval_m3_batch_contract as ev

import pandas as pd


def changed_windows(rows, reference):
    """只看同包的实际训练成员，不将请求月数、特征数、目标或拟合参数当作样本变化。"""
    left,right = ({r["window_id"]:r for r in seq} for seq in (rows,reference))
    if set(left) != set(right) or len(left)!=len(rows) or len(right)!=len(reference):
        raise ValueError("fold ledger window mismatch")
    for w,l in left.items():
        r = right[w]
        if (not l["train_row_ids_hash"] or not r["train_row_ids_hash"]
                or l["valid_row_ids_hash"] != r["valid_row_ids_hash"]):
            raise ValueError("missing training identity or different validation population")
    return sorted(w for w,l in left.items() if l["train_row_ids_hash"] != right[w]["train_row_ids_hash"])


def card(f,target):
    picks = ev.picks(f)
    s1,s2 = (set(ev.picks(f,col)[ev.KEY].itertuples(index=False,name=None)) for col in ev.SEEDS)
    return dict(n_windows=f.window_id.nunique(), candidates=len(f), native=ev.native_metrics(f,target),
                rank_ic_unit=ev.rank_ic(f.raw_score,f.unit), rank_ic_unb=ev.rank_ic(f.raw_score,f.y_unb),
                equal_volume_top25=ev.ledger(picks),
                # 在各自来源重新排序与归因全局名单是两种问题，互不冒充。
                source_reselected_top25={k:ev.ledger(ev.picks(g)) for k,g in f.groupby("price_origin",sort=True)},
                source_fixed_top25={k:ev.ledger(picks[picks.price_origin.eq(k)]) for k in sorted(f.price_origin.unique())},
                seed_top25_overlap=len(s1&s2)/len(s1),
                # 先全局选一次再归因，避免把季内重选当成同一批选单的分项。
                fixed_top25_seasons={s:ev.ledger(picks[picks.season.eq(s)]) for s in sorted(f.season.unique())})


def contrast(f,ref,target,view_windows):
    if not view_windows:
        return {"status":"NO_DIFFERENT_TRAINING_WINDOWS","window_count":0}
    a,b = (x[x.window_id.isin(view_windows)] for x in (f,ref))
    # 没有成对概率的目标（如 UNIT）仍可用共同 Top25 计量，但不存在 LL/Brier 配对差。
    paired_target = target if "prob_unb" in a and "prob_unb" in b else "UNIT"
    delta = ev.paired(a,b,paired_target)["delta_candidate_minus_C1"] # 共享函数旧字段名；这里的 ref 不一定是 C1。
    return dict(status="OK",windows=view_windows,candidate=card(a,target),paired_candidate_minus_reference=delta)


def load(folder,receipt,scope):
    lane, exp, target = (receipt[k] for k in ("track","exp_id","target"))
    if (receipt["scope"] != scope or receipt["status"] != "DONE" or exp not in hist.MONTHS
            or target not in hist.TARGET or lane not in ev.LANES):
        raise ValueError("mismatched history receipt")
    path = folder/f"{lane}_{exp}_{target}.parquet"
    if hist.base.file_sha(path) != receipt["oof_sha256"]:
        raise ValueError("history OOF SHA mismatch")
    f = ev.normalize(pd.read_parquet(path),lane,target)
    counts = {r["window_id"]:r["valid_rows"] for r in receipt["folds"]}
    if (counts != f.groupby("window_id").size().to_dict() or len(counts) != len(receipt["folds"])
            or len(counts) != (scope["smoke_windows"] or 31) or not f.market.isin(hist.GC).all()):
        raise ValueError("not exact common goal/corner evaluation scope")
    return f


def evaluate(folder,active=ev.ACTIVE):
    folder = Path(folder)
    scope = ev.read_json(folder/"scope.json")
    receipts = [ev.read_json(p) for p in sorted(folder.glob("*.receipt.json"))]
    if not receipts or [l for r in receipts for l in r["folds"]] != ev.read_json(folder/"fold_ledger.json"):
        raise ValueError("fold_ledger missing or disagrees with receipts")
    records = {(r["track"],r["exp_id"],r["target"]):r for r in receipts}
    if len(records) != len(receipts):
        raise ValueError("duplicate history experiment identity")
    watch = ev.read_json(active)["watchlist_only_markets"]
    if not isinstance(watch,list) or not watch:
        raise ValueError("missing frozen watchlist")
    report = dict(scope=scope,note="历史对照；B1−B0 还可能含 22/23 以前可用历史差异，旧 C1 缺逐窗训练成员证明。"
                  "B0 不推断训练账，UNIT 不虚报 LogLoss。旧策略仅在 GC16 球角子池回放，zpen 同时点参照池不含牌盘，不等于原 ALL20 选单。仅当完整共同键相同才对比。",cells={})
    for (lane,exp,target),r in records.items():
        f = load(folder,r,scope)
        wins = sorted(f.window_id.unique())
        row = report["cells"][f"{lane}_{exp}_{target}"] = dict(track=lane,experiment=exp,target=target,
                    clock=r["clock"],all_windows=card(f,target),gc16_only_old_policy_diagnostic=ev.policy(f,lane,target,watch),
                    comparisons={})
        controls = []
        if exp==hist.B1:
            controls.append(("market_scope",hist.B0,"UNB"))
        elif exp==hist.B2:
            controls.append(("feature_scope",hist.B1,target))
        elif exp!=hist.B0:
            controls.append(("history_length",hist.B2,target))
        if target!="UNB":
            controls.append(("target",exp,"UNB"))
        for dim,exp0,target0 in controls:
            dest = row["comparisons"][dim] = {"reference":f"{exp0}/{target0}"}
            ref = records.get((lane,exp0,target0))
            if not ref:
                dest.update(ev.blocked("缺对应对照产物；可在同目录补跑指定实验"))
                continue
            if ref["data_sha256"] != r["data_sha256"] or ref["clock"] != r["clock"]:
                raise ValueError("different data/clock")
            base_f = load(folder,ref,scope)
            if sorted(base_f.window_id.unique()) != wins:
                raise ValueError("different evaluation windows")
            # 非 UNB 的 B1 与 B0 不能冒称纯市场效应；目标之间也以同配方独立比较。
            if dim=="market_scope" and target!=target0:
                dest.update(ev.blocked("B0 只有 UNB，不能将目标变化归因于市场"))
                continue
            dest["all_windows"] = contrast(f,base_f,target,wins)
            if dim=="history_length":
                effective = changed_windows(r["folds"],ref["folds"])
                dest["different_training_windows"] = contrast(f,base_f,target,effective)
    return report


def write(report,out):
    out.mkdir(parents=True,exist_ok=True)
    hist.batch.save_json(out/"history_eval.json",report)
    md = ["# 历史记忆对照",report["note"],"",
          "|轨 / 实验 / 目标|视图|窗|LogLoss 或 RMSE|Rank IC(unit)|同量 Top25 单数 / 纯单位 / 含推算水位|种子重合|每场差 95% CI（水位）|",
          "|---|---|---:|---:|---:|---|---:|---|"]
    for name,row in report["cells"].items():
        views = [("单格全窗",dict(candidate=row["all_windows"]))]
        for dim,c in row["comparisons"].items():
            if c.get("status")=="BLOCKED":
                views.append((dim,c))
            else:
                views.extend((dim+"/"+key+" vs "+c["reference"],c[key]) for key in ("all_windows","different_training_windows") if key in c)
        for label,v in views:
            if "candidate" not in v:
                md.append(f"|{name}|{label}：{v['status']} {v.get('reason','')}|||||||")
                continue
            m = v["candidate"]; t = m["equal_volume_top25"]; n = m["native"]
            ci = v.get("paired_candidate_minus_reference",{}).get("top25_water_pnl_per_common_fixture")
            interval = f"[{ci['ci_low']:.6g}, {ci['ci_high']:.6g}]" if ci else "—"
            md.append(f"|{name}|{label}|{m['n_windows']}|{n.get('unb_log_loss',n.get('rmse')):.5f}|{m['rank_ic_unit']}|"
                      f"{t['rows']} / {t['units']:.2f} / {t['water_pnl']:.2f}|{m['seed_top25_overlap']:.3f}|{interval}|")
    md.append("\n固定选单的分季表现、五态原生损失、旧策略与配对区间详见同目录 JSON；Live J1 不是实际 T−20。")
    (out/"history_eval.md").write_text("\n".join(md)+"\n",encoding="utf-8-sig")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-dir",type=Path,required=True)
    parser.add_argument("--out-dir",type=Path,required=True)
    args=parser.parse_args()
    write(evaluate(args.oof_dir),args.out_dir)
