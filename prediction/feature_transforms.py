"""Side-effect-free input transform shared by frozen inference and fold-isolated research."""
import numpy as np


def kind_sides(frame):
    total = frame.kind.isin(("total", "team_total"))
    if not ((total & frame.side_tag.isin(("over", "under"))) |
            (frame.kind.eq("hcap") & frame.side_tag.isin(("home", "away")))).all():
        raise ValueError("盘口类型/方向非法")
    return total.to_numpy(dtype=bool)


def valid_card_refs(series):
    """Same provenance dialect as the live card gate; do not coerce missing values."""
    if not series.isin(("0", "1")).all():
        raise ValueError("missing referee eligibility provenance")
    return series.eq("1")


def relative_ref_inter(frame, frozen):
    """ref_cards_bayes already carries the side sign. Non-card rows are structural zero."""
    card = frame.mcat.eq("card").to_numpy()
    out = np.zeros(len(frame), dtype=np.float64)
    if not card.any():
        return out
    if not isinstance(frozen, dict) or not isinstance(frozen.get("league"), dict):
        raise ValueError("missing frozen referee league mean")
    means = frozen["league"]
    if not np.isfinite([frozen["global"], *means.values()]).all():
        raise ValueError("nonfinite frozen referee league mean")
    sub = frame.loc[card]
    kind_sides(sub)
    sign = np.where(sub.side_tag.isin(("home", "over")), 1., -1.)
    league = sub.league.map(means).fillna(frozen["global"]).to_numpy(dtype=np.float64)
    raw = sub.ref_cards_bayes.to_numpy(dtype=np.float64)
    out[card] = np.where(valid_card_refs(sub.referee_valid).to_numpy(dtype=bool), raw-sign*league, np.nan)
    return out


def matrix(frame, cols, spec=None, means=None, one_hot=None, ref_means=None):
    """Transform in training order. No means, imputers or labels are inferred from prediction rows."""
    spec = {} if spec is None else spec
    if not isinstance(spec, dict):
        raise ValueError("invalid feature transform contract")
    generated = {}
    if one_hot:
        kind_sides(frame)
        for column, levels in one_hot:
            if not frame[column].isin(levels).all():
                raise ValueError("未知类别 " + column)
            generated.update({column + "_" + v: frame[column].eq(v).to_numpy(dtype=np.float64) for v in levels})
    groups = spec.get("center_by_kind")
    if spec.get("ref_relative"):
        frozen = ref_means if ref_means is not None else spec.get("ref_league_means")
        generated["card_ref_inter"] = relative_ref_inter(frame, frozen)
    if "is_over" in cols or groups is not None:
        total = kind_sides(frame)
        sign = np.where(frame.side_tag.isin(("home", "over")), 1., -1.)
        generated["is_over"] = np.where(total, sign, 0.)
    if groups is not None:
        if not isinstance(groups, dict) or not isinstance(means, dict) or set(means) != set(groups):
            raise ValueError("缺少冻结分桶均值")
    if generated:
        x = np.column_stack([generated[c] if c in generated else frame[c].to_numpy(dtype=np.float64) for c in cols])
    else:
        x = frame.loc[:, list(cols)].to_numpy(dtype=np.float64, copy=True)
    if groups is not None:
        for kind, names in groups.items():
            mu = means[kind]
            if not isinstance(mu, dict) or set(mu) != set(names) or not np.isfinite(list(mu.values())).all():
                raise ValueError("冻结分桶均值不合法")
            rows = frame.kind.eq(kind).to_numpy()
            for c in names:
                x[rows, cols.index(c)] -= sign[rows] * mu[c]
    if "margin_sharpe_clip" in spec:
        lo, hi = spec["margin_sharpe_clip"]
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("invalid margin_sharpe_clip")
        j = cols.index("margin_sharpe")
        x[:, j] = np.clip(x[:, j], lo, hi)
    if "bin_width" in spec or "bin_columns" in spec:
        width = spec.get("bin_width")
        names = spec.get("bin_columns")
        if not names or not isinstance(width, (int, float)) or not np.isfinite(width) or width <= 0:
            raise ValueError("invalid binning contract")
        for c in names:
            j = cols.index(c)
            x[:, j] = np.rint(x[:, j] / width) * width
    if "zero_column" in spec:
        x[:, cols.index(spec["zero_column"])] = 0.
    return x
