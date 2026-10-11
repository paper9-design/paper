"""Exact check of guaranteed evasion under padding, for tree ensembles.

After appending k = r*n bytes of one value, Proposition 1 bounds the new entropy of the section in
[lam*H, lam*H + h(lam)], lam = 1/(1+r), whatever the section content. A detected section "evades with
certainty" at padding r if the model score is <= tau for EVERY entropy in that interval.

An XGBoost model is piecewise constant in each feature, with breakpoints at its split values. With the
sizes fixed by r, the only features that move with the entropy are `entropy` itself and `log_B`
(= log1p(n' * H / 8), monotone in H). The interval is therefore cut into finitely many pieces on which the
score is constant, and evaluating one point per piece gives the exact maximum score over the interval.
We evaluate the two endpoints, every breakpoint inside the interval and the midpoint of every piece
(a superset of what is needed, so the check is exact up to the float32 resolution XGBoost uses).
"""
import numpy as np

ENTROPY_FEATURES = ("entropy", "log_B")


def hb(l):
    l = np.clip(l, 1e-12, 1 - 1e-12)
    return -(l * np.log2(l) + (1 - l) * np.log2(1 - l))


def entropy_bounds(H, raw, r):
    """Interval of Proposition 1 for padding ratio r; sections with no bytes on disk cannot be padded."""
    lam = 1.0 / (1.0 + r)
    lo = lam * H
    up = np.minimum(lo + hb(lam), 8.0)
    empty = raw == 0
    return np.where(empty, H, lo), np.where(empty, H, up)


def split_values(model, cols):
    """Split thresholds of the fitted XGBoost model on the entropy-dependent features."""
    booster = model.get_booster()
    names = booster.feature_names or [f"f{i}" for i in range(len(cols))]
    fmap = dict(zip(names, cols))
    t = booster.trees_to_dataframe()
    t = t[t.Feature != "Leaf"]
    col = t.Feature.map(fmap)
    return {c: np.unique(t.loc[col == c, "Split"].to_numpy(float)) for c in ENTROPY_FEATURES if c in cols}


def candidate_entropies(thr, lo, up, newraw):
    """Per-section candidate entropies covering every constant piece of the model on [lo, up]."""
    t_e = thr.get("entropy", np.empty(0))
    t_b = thr.get("log_B", np.empty(0))
    owner, vals = [], []
    for i in range(len(lo)):
        a, b = lo[i], up[i]
        pts = [np.array([a, b])]
        if len(t_e):
            pts.append(t_e[(t_e > a) & (t_e < b)])
        if len(t_b) and newraw[i] > 0:
            h = 8.0 * np.expm1(t_b) / newraw[i]          # entropy at which log_B crosses each split
            pts.append(h[(h > a) & (h < b)])
        p = np.unique(np.concatenate(pts))
        if len(p) > 1:
            p = np.concatenate([p, (p[:-1] + p[1:]) / 2])
        owner.append(np.full(len(p), i))
        vals.append(p)
    return np.concatenate(owner), np.concatenate(vals)


def max_score_over_interval(model, cols, d, r, featurize, chunk=2_000_000):
    """Exact maximum score of each row of d over all entropies reachable by padding ratio r.

    featurize(rows, r, He) must return a DataFrame with the model columns for the padded sections,
    where `rows` is d indexed by section and He the entropy to assign to each row.
    """
    H = d.entropy.to_numpy(float)
    raw = d.size_of_data.to_numpy(float)
    lo, up = entropy_bounds(H, raw, r)
    owner, he = candidate_entropies(split_values(model, cols), lo, up, raw * (1 + r))
    smax = np.full(len(d), -np.inf)
    for s in range(0, len(owner), chunk):
        o = owner[s:s + chunk]
        X = featurize(d.iloc[o], r, he[s:s + chunk])[cols].to_numpy()
        np.maximum.at(smax, o, model.predict_proba(X)[:, 1])
    return smax


def certified_evasion(model, cols, d, r, tau, featurize):
    """True where the padded section scores <= tau for every reachable entropy (evasion with certainty)."""
    return max_score_over_interval(model, cols, d, r, featurize) <= tau
