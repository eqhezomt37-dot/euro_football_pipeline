"""Frozen Big5 live inference. Consume verified bytes; no fit, implicit feature fill or file re-open."""
from io import BytesIO
import json

import numpy as np
from scipy.special import softmax

from prediction.feature_transforms import matrix


SEEDS = (42, 2024, 7, 100, 2025)
PRIOR = ("pFL_mkt", "pHL_mkt", "pP_mkt", "pHW_mkt", "pFW_mkt")
UNIT = np.array([-1., -.5, 0., .5, 1.])


def predict(rows, columns, dual, card, mask, *, seeds=SEEDS, feature_transforms=None, center_means=None):
    import lightgbm as lgb
    import xgboost as xgb

    if rows.empty:
        return np.empty((0, 5))
    x = matrix(rows, columns, feature_transforms, center_means)
    if np.isinf(x).any():
        raise ValueError("infinite feature")
    legal = (mask[:, None] & (1 << np.arange(5))) != 0
    if not legal.any(axis=1).all():
        raise ValueError("empty legal support")
    p = rows.loc[:, list(PRIOR)].to_numpy(dtype=np.float64, copy=True)
    # B04's documented masked-uniform fallback applies to unavailable market priors only.
    if np.isinf(p).any() or (p[np.isfinite(p)]<0).any() or np.any((~legal)&np.isfinite(p)&(p!=0)):
        raise ValueError("invalid numeric market prior")
    missing = np.isnan(p).any(axis=1)
    p[missing] = legal[missing] / legal[missing].sum(axis=1, keepdims=True)
    if (p < 0).any() or p[~legal].any() or not np.allclose(p.sum(1), 1., rtol=0, atol=1e-8):
        raise ValueError("invalid market prior")
    theory = np.log(np.maximum(p, 1e-35))

    def restrict(raw, bits):
        prob = np.where(bits, softmax(raw, axis=1), 0.)
        mass = prob.sum(1, keepdims=True)
        if not np.isfinite(mass).all() or (mass <= 0).any():
            raise ValueError("invalid model distribution")
        return prob / mass

    def dm(a, margin):
        return xgb.DMatrix(a, feature_names=columns, base_margin=margin, nthread=1)

    def booster(raw):
        b = xgb.Booster(params={"nthread": 1})
        b.load_model(bytearray(raw))
        return b

    result = np.empty_like(p)
    is_card = rows.mcat.eq("card").to_numpy() if card is not None else np.zeros(len(rows), dtype=bool)
    if not rows.mcat.isin(("card", "corner", "goal")).all():
        raise ValueError("unknown market category")
    use = ~is_card
    if use.any():
        priors = json.loads(dual["prior.json"])["legal_mask_priors"]
        hist = np.stack([priors.get(str(m), b / b.sum()) for m, b in zip(mask[use], legal[use])])
        mat = dm(x[use], np.log(np.maximum(hist, 1e-35)))
        bsum = np.zeros_like(hist)
        csum = np.zeros_like(hist)
        for seed in seeds:
            tree = lgb.Booster(model_str=dual[f"b04b_lgbm_seed_{seed}"].decode())
            bsum += restrict(tree.predict(x[use], raw_score=True, num_threads=1) + theory[use], legal[use])
            raw = booster(dual[f"b04c_xgb_seed_{seed}"]).predict(mat, output_margin=True)
            csum += restrict(raw.astype(np.float64), legal[use])
        result[use] = .5 * (bsum + csum) / len(seeds)
    if is_card.any():
        with np.load(BytesIO(card["prior.npz"]), allow_pickle=False) as z:
            x1 = x[is_card]
            s = (np.where(np.isfinite(x1), x1, z["fill"]) - z["mean"]) / z["scale"]
            margin = np.column_stack((s, np.ones(len(s)))) @ z["coef"] + theory[is_card]
        pr = restrict(margin, legal[is_card])
        mat = dm(x1, np.log(np.maximum(pr, 1e-35)))
        raw = booster(card["xgb.json"]).predict(mat, output_margin=True).astype(np.float64)
        result[is_card] = restrict(raw, legal[is_card])
    return result
