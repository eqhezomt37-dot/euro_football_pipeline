"""复用冻结 51F，验证牌头线性收缩和六组临场门槛。"""
from itertools import groupby
from io import StringIO
import json
from tempfile import TemporaryDirectory
import time

from scripts import v4_t20_card_window_and_51f as old
from scripts.v4_cards_stress_head import predict_prior
from scripts.v4_live_policy_deepdive import _input_fields
from scripts.v4_cards_076_evidence import UNIT
from scripts.v4_recipes import PROVENANCE_COLS, POLICY

import numpy as np
import pandas as pd
from products.policy import _FIVE_P, _LiveReplay, mirror_five_state
from threadpoolctl import threadpool_limits


ARTIFACTS = old.MAIN / "artifacts"
SEALED = ARTIFACTS / "v4_t20_card_window_and_51f_v1"
FORMAL = SEALED / "formal"
EXTRA = SEALED / old.NARROW31
OUT = ARTIFACTS / "v4_51f_cardsmooth_gate_31w_v1"
guard, b4 = old.guard, old.b4
need, sha = old.need, old.sha
BASE, ANCHOR = (old.NAMES[i] + " · 31窗" for i in (0, 2))
ALPHAS = (0., .5, .7, .85, 1.)
SCOPES = ("all", "observed_only")
DEFAULT = (.06, .70, .30)
GATES = ((.08, .70, .30), (.10, .70, .30), (.06, .75, .30),
         (.06, .80, .30), (.06, .70, .20), (.08, .75, .25))
WINDOW = "2025-26_2026-03"


def signed(path, expected, inputs):
    digest = sha(path)
    need(digest == expected, f"封存输入验签失败 {path}")
    inputs[path.relative_to(ARTIFACTS).as_posix()] = digest
    return path


def load_predictions(inputs):
    # 扩展评估回执锁定空窗、原始分片、补跑分片与冻结权重。
    path = EXTRA / "evaluation/receipt.json"
    inputs[path.relative_to(ARTIFACTS).as_posix()] = sha(path)
    manifest = json.loads(path.read_bytes())
    skipped = set(manifest["skipped_no_eligible_opportunity"])
    windows = [w for w in old.d.WINDOWS if w not in skipped]
    partitions = manifest["partition_sha"]
    need(len(old.d.WINDOWS) == 31 and len(windows) == 28 and skipped <= set(old.d.WINDOWS)
         and set(old.SIX) <= set(windows)
         and set(partitions) == set(windows) | {"freeze"} |
         {f"{old.NARROW31}/{w}" for w in windows if w not in old.SIX}, "31 窗封存清单不符")
    recs, parts = {}, []
    for w in (*windows, "freeze"):
        folder = FORMAL / w
        rec = json.loads(signed(folder / "receipt.json", partitions[w], inputs).read_bytes())
        recs[w] = rec
        need(rec["window"] == w and not rec["smoke"] and rec["illegal_mass"] == 0
             and pd.Timestamp(rec["max_ready"]) < pd.Timestamp(rec["cutoff"]), f"窗口边界不符 {w}")
        for name, digest in rec["files"].items():
            signed(folder / name, digest, inputs)
        if w == "freeze":
            need(pd.Timestamp(rec["cutoff"]) == old.END and rec["final"] and rec["narrow"], "冻结边界不符")
            continue
        part = pd.read_parquet(folder / "predictions.parquet")
        if w not in old.SIX:
            folder = EXTRA / w
            key = f"{old.NARROW31}/{w}"
            extra = json.loads(signed(folder / "receipt.json", partitions[key], inputs).read_bytes())
            need(extra["context"]["base_receipt"] == partitions[w] and extra["context"]["window"] == w
                 and extra["cutoff"] == rec["cutoff"] and extra["illegal_mass"] == 0, f"补跑来源不符 {w}")
            patch = pd.read_parquet(signed(folder / "predictions.parquet", extra["files"]["predictions.parquet"], inputs))
            old.align_narrow(part, patch.drop(columns=old.NARROW_PROBS))
            part[old.NARROW_PROBS] = patch[old.NARROW_PROBS].to_numpy()
        need(len(part) == rec["valid_rows"] and part.window_id.eq(w).all(), f"窗口覆盖不符 {w}")
        parts.append(part)
    return guard.s.prepare(pd.concat(parts, ignore_index=True)), recs, manifest


def load_dev_cards():
    raw, identity = old.source("dev", portable=True)
    need(set(raw.season) == set(old.COHORT), "开发底表季别不符")
    old.d.c.valid_source(raw)
    cfg = b4.base.load_config(old.ROOT / "configs/research_base_v1.yaml")
    need(b4.base.semantic(cfg) == old.cd.CFG_SHA, "开发底表配方不符")
    dev = old.eligible(b4.base.prepare(raw, "big5_live", cfg, allow_m008_floor_proxy=True))
    return dev, enrich_cards(dev), identity


def enrich_cards(frame):
    return b4.enrich(b4.contract_quotes(frame.loc[frame.mcat.eq("card")]), "B04_B_5state_init_score")


def smooth_window(dev, cards, signed_rows, w, rec, cols):
    rolling, _, valid, cutoff = old.split(dev, w)
    tr = cards.loc[cards.index.intersection(rolling.index, sort=False)]
    va = cards.loc[cards.index.intersection(valid.index, sort=False)]
    # 复用封存模型的 36 个月成熟区间，逐行验合同后再回填概率。
    need((len(tr), len(valid), cutoff.isoformat()) ==
         (rec["rolling_card_rows"], rec["valid_rows"], rec["cutoff"])
         and set(tr.season) <= set(old.COHORT) and set(va.season) <= set(old.DEV)
         and not tr.match_id.isin(va.match_id).any()
         and tr._ready.ge(tr.kickoff_utc + pd.Timedelta(minutes=150)).all()
         and tr._ready.between(cutoff - pd.DateOffset(months=36), cutoff, inclusive="left").all()
         and tr._decision.lt(cutoff).all(), f"牌头成熟边界不符 {w}")
    old.align_narrow(signed_rows, old.prediction_meta(valid, w))
    return old.cd.smooth(tr, va, cols)[0]


def blend_cards(frame, base, smooth, alpha):
    out = base.copy()
    card = frame.mcat.eq("card").to_numpy()
    if alpha:
        out[card] = (1. - alpha) * base[card] + alpha * smooth
    legal = (frame.legal_mask.to_numpy(np.int64)[:, None] & (1 << np.arange(5))) != 0
    need(np.isfinite(out).all() and (out >= 0.).all() and (out[~legal] == 0.).all()
         and np.allclose(out.sum(axis=1), 1., atol=1e-12, rtol=0.), "五态概率或合法质量异常")
    return out


def replay_frame(pool, probs):
    # 保留原有镜像键，只补充输入中已有的审计证据。
    fields = list(dict.fromkeys(_input_fields(pool) + [c for c in PROVENANCE_COLS if c in pool]))
    f = pool[fields].assign(rowid=pool.index.to_numpy(np.int64), ev_unit=probs @ UNIT)
    f[list(_FIVE_P)] = probs
    # 镜像必须先看到完整互补报价，之后才按来源池独立运行选单。
    return mirror_five_state(f)


def pick_gates(frame, gates):
    picked = {}
    for floor, group in groupby(sorted(gates), key=lambda gate: gate[0]):
        batch = list(group)
        if batch == [DEFAULT]:
            picked[DEFAULT] = guard.select_rows(frame, .70)[0]
            continue
        replay = _LiveReplay(frame, ev_floor=floor, water_min=POLICY["hk_min"])
        # 同一 EV 底线的分位与容量共享同一次报价、成熟历史和波次整理。
        replay.thresholds(POLICY["days"], None, [q for _, q, _ in batch])
        for gate in batch:
            _, q, cap = gate
            cell = (POLICY["days"], q, None)
            rows, _ = replay.run([cell], cap_mode="ratio", cap_ratio=cap)[cell]
            need(not rows.match_id.duplicated().any() and rows.hk_odds.ge(.70).all(), "重复比赛或低于水门")
            picked[gate] = rows.rowid.to_numpy(np.int64)
    return picked


def report_rows(name, picks, weeks):
    dev = picks.loc[picks.season.isin(old.DEV)]
    st = guard.p.stats(picks.loc[picks.season.eq(old.STRESS)])
    text = (f"{st['n']}单 · {100 * st['unb']:.2f}% · {st['pure']:+g}U / {st['w']:+.2f}W"
            if st["n"] else "0单（独立重放）")
    row = guard.row15(name, dev, weeks, text)
    obs = dict(zip(old.ev.OBS, [name, len(dev), row["不败率"], row["纯 unit"], row["实水 PnL"], row["实际 ROI"]]))
    return row, obs


def verify_anchor(row, expected, columns):
    # 按封存 CSV 原格式逐字段比较，包含显示精度和压力季整格。
    actual = pd.DataFrame([row], columns=columns).to_csv(index=False, float_format="%.2f")
    rendered = pd.read_csv(StringIO(actual), dtype=str, keep_default_na=False)
    target = expected.loc[expected.iloc[:, 0].eq(row[columns[0]])]
    pd.testing.assert_frame_equal(rendered, target.reset_index(drop=True), obj="锚点验签")


def dev_rank(picks):
    need(len(picks) and set(picks.season) <= set(old.DEV), "alpha 只能使用开发季选单")
    s = guard.p.stats(picks)
    return s["unb"], s["hit"], -s["dd"], -s["loss"], -s["days"], s["w"]


def verify_replay_gap(dev, stress):
    # 跨季没有同场去重、日容量或最近 60 天阈值的共享状态时，可单独重放。
    need(dev.decision_at.max() < stress.decision_at.min() - pd.Timedelta(days=60)
         and not stress.match_id.isin(dev.match_id).any(), "开发季与压力季仍共享选单状态")


def main(*, smoke=False):
    start = time.monotonic()
    completed = 0
    total = 3 if smoke else 42

    def progress(message, advance=True):
        nonlocal completed
        completed += advance
        elapsed = time.monotonic() - start
        eta = elapsed * (total - completed) / max(completed, 1)
        print(f"[{time.strftime('%H:%M:%S')}] [{completed}/{total}] {message} | "
              f"本步 {elapsed - progress.last:.1f}s | 预计剩余 {eta:.0f}s", flush=True)
        progress.last = elapsed

    progress.last = 0.
    progress("核对全窗封存输入", False)
    inputs = {}
    dev, recs, manifest = load_predictions(inputs)
    need(old.SOURCE == ARTIFACTS / "v4_true_t20_native_v1", "只允许使用主仓签名底表")
    expected = {scope: pd.read_csv(signed(EXTRA / "evaluation" / name, manifest["files"][name], inputs),
                                  dtype=str, keep_default_na=False)
                for scope, name in zip(SCOPES, ("all15.csv", "observed6.csv"))}
    picks_file = signed(EXTRA / "evaluation/selected.parquet", manifest["files"]["selected.parquet"], inputs)
    archived_picks = pd.read_parquet(picks_file)
    progress("原始分片、冻结权重与锚点表验签通过")

    stress, stress_id = old.pressure(manifest["identity"], True, recs["freeze"], formal=FORMAL, base_only=True)
    need(stress_id == manifest["stress_source"], "冻结压力底表签名不符")
    pool = pd.concat([dev, stress], ignore_index=True)
    observed = guard.verify_scope(pool)
    scopes = dict(zip(SCOPES, (pool.index, pool.index[observed])))
    den = guard.p.source_denoms(dev)
    all_rows, obs_rows = [], []
    cols = [c for c in old.features() if c not in old.DROP]
    need(len(cols) == 51 and old.features() == manifest["identity"]["features"], "51F 特征不符")
    for tag, label in (("base", BASE), ("narrow", ANCHOR)):
        probs = pool[[tag + "_" + p for p in _FIVE_P]].to_numpy()
        frame = replay_frame(pool, blend_cards(pool, probs, None, 0.))
        for scope, idx in scopes.items():
            ids = pick_gates(frame.loc[idx], [DEFAULT])[DEFAULT]
            pick = pool.loc[ids]
            check_cols = old.d.s.KEY + ["season", "unit", "hk_odds", "pnl_w", "decision_at"]
            ref = archived_picks.loc[archived_picks.arm.eq(tag) & archived_picks.pool.eq(scope), check_cols]
            pd.testing.assert_frame_equal(pick[check_cols].reset_index(drop=True), ref.reset_index(drop=True),
                                          check_exact=True, obj=f"{label} {scope} 逐单锚点")
            row, obs = report_rows(label, pick, den[scope]["weeks"])
            actual, columns = (row, guard.s.NEW) if scope == "all" else (obs, old.ev.OBS)
            verify_anchor(actual, expected[scope], columns)
            (all_rows if scope == "all" else obs_rows).append(actual)
    progress("54F 与 51F 的逐单及两张锚点表零误差通过")

    raw, cards, dev_id = load_dev_cards()
    need(dev_id["rows"] == manifest["identity"]["source"]["rows"], "开发底表签名不符")
    windows = [WINDOW] if smoke else [w for w in recs if w != "freeze"]
    priors = []
    for w in windows:
        rows = dev.loc[dev.window_id.eq(w)]
        p = smooth_window(raw, cards, rows, w, recs[w], cols)
        priors.append(p)
        blend_cards(rows, rows[old.NARROW_PROBS].to_numpy(), p, 1.)
        progress(f"{w} 牌头因果平滑完成")
    if smoke:
        return
    del raw, cards
    smooth_dev = np.concatenate(priors)
    base_dev = dev[old.NARROW_PROBS].to_numpy()
    # 先记录开发季牌预测的五态 Brier，再仅按开发季全池选单确定 alpha。
    labels = np.searchsorted(UNIT, dev.loc[dev.mcat.eq("card"), "unit"])
    target = np.eye(5)[labels]
    brier, ranked, dev_picks = {}, {}, {}
    for alpha in ALPHAS:
        probs = blend_cards(dev, base_dev, smooth_dev, alpha)
        brier[str(alpha)] = float(np.square(probs[dev.mcat.eq("card")] - target).sum(axis=1).mean())
        ids = pick_gates(replay_frame(dev, probs), [DEFAULT])[DEFAULT]
        dev_picks[alpha] = ids
        ranked[alpha] = dev_rank(dev.loc[ids])
        progress(f"α={alpha:g} 开发季全池回放完成")
    best = max(ALPHAS, key=ranked.__getitem__)
    progress(f"开发季锁定 alpha={best:g}，开始固定门槛回放")

    # 冻结先验已由 2026-07-01 前成熟牌样本拟合，压力季只读推理。
    verify_replay_gap(dev, stress)
    with np.load(FORMAL / "freeze/card51/prior.npz", allow_pickle=False) as state:
        smooth_stress = predict_prior(enrich_cards(stress), cols, state)
    stress = pool.iloc[len(dev):]
    base_stress = stress[old.NARROW_PROBS].to_numpy()
    for alpha in ALPHAS:
        gates = ([DEFAULT] if alpha else []) + (list(GATES) if alpha in (0., best) else [])
        frame_dev = replay_frame(dev, blend_cards(dev, base_dev, smooth_dev, alpha))
        frame_stress = replay_frame(stress, blend_cards(stress, base_stress, smooth_stress, alpha))
        for scope, idx in scopes.items():
            dev_gates = [gate for gate in gates if scope != "all" or gate != DEFAULT]
            picked_dev = pick_gates(frame_dev.loc[idx[idx < len(dev)]], dev_gates)
            if scope == "all" and DEFAULT in gates:
                picked_dev[DEFAULT] = dev_picks[alpha]
            picked_stress = pick_gates(frame_stress.loc[idx[idx >= len(dev)]], gates)
            for gate, ids in picked_dev.items():
                ev, q, cap = gate
                name = (f"Part 1 · α={alpha:g}" if gate == DEFAULT else
                        f"Part 2 · α={alpha:g} · EV>{ev:.2f} / q{q * 100:.0f} / Cap{cap:.0%}")
                row, obs = report_rows(name, pool.loc[np.r_[ids, picked_stress[gate]]], den[scope]["weeks"])
                (all_rows if scope == "all" else obs_rows).append(row if scope == "all" else obs)
        progress(f"α={alpha:g} 固定方案及压力季回放完成")

    # 在主仓落轻量汇总，回执最后发布并记录文件指纹。
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT, prefix=".eval-") as tmp:
        stage = OUT / tmp
        for name, rows, columns in (("all15.csv", all_rows, guard.s.NEW), ("observed6.csv", obs_rows, old.ev.OBS)):
            rows[2:] = sorted(rows[2:], key=lambda row: row[columns[0]])
            pd.DataFrame(rows, columns=columns).to_csv(stage / name, index=False, encoding="utf-8-sig", float_format="%.2f")
        old.write(stage / "receipt.json", dict(input_sha256=inputs, native_dev=dev_id, native_stress=stress_id,
                  anchor="PASS", illegal_mass=0.0, seconds=round(time.monotonic() - start, 2),
                  planned_windows=31, active_windows=windows, tree_fits=0, cardsmooth_fits=len(windows),
                  alpha=best, alpha_rank=["unbeaten", "nonpush_hit", "-dd", "-loss", "-days", "water"],
                  alpha_dev_rank={str(k): v for k, v in ranked.items()}, dev_card_brier=brier,
                  pressure_for_selection=False, files={p.name: sha(p) for p in stage.iterdir()}))
        for name in ("all15.csv", "observed6.csv", "receipt.json"):
            (stage / name).replace(OUT / name)
    progress("完整两张表与验签回执已写入")


if __name__ == "__main__":
    import sys
    with threadpool_limits(limits=1):
        main(smoke=sys.argv[1:] == ["--smoke"])
