"""Self-test of exact_certificate.py on synthetic section headers (no dataset needed).

    python extended/test_exact_certificate.py

Checks, for E, E+S and B+raw+vsize models and every padding ratio, that the exact maximum score over the
entropy interval equals the maximum over a very dense grid (up to pieces narrower than the grid step), and
that the exact check is never less strict than the 11-point grid.
"""
import os, sys
import numpy as np, pandas as pd
from xgboost import XGBClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_certificate import entropy_bounds, max_score_over_interval

rng = np.random.default_rng(0)
N = 4000
y = rng.integers(0, 2, N)
H = np.clip(np.where(y == 1, rng.choice([7.9, 6.6, 4.0], N, p=[.3, .5, .2]), 6.2) + rng.normal(0, .5, N), 0, 8)
raw = np.where(rng.random(N) < .02, 0, np.round(np.exp(rng.normal(11 + .5 * y, 1.2, N))))
H = np.where(raw == 0, 0.0, H)
vs = raw * np.exp(rng.normal(.1 + .3 * y, .3, N))
d = pd.DataFrame({"entropy": H, "size_of_data": raw, "virtual_size": vs})

def add_features(x):
    x["log_raw"] = np.log1p(x.size_of_data); x["log_vsize"] = np.log1p(x.virtual_size)
    x["log_ratio"] = x.log_vsize - x.log_raw; x["log_B"] = np.log1p(x.size_of_data * x.entropy / 8.0)
    return x
add_features(d)

def featurize(rows, r, He, mode="grow"):
    raw_ = rows.size_of_data.to_numpy(float)
    out = pd.DataFrame({"entropy": He, "size_of_data": raw_ * (1 + r),
                        "virtual_size": rows.virtual_size.to_numpy(float) + (raw_ * r if mode == "grow" else 0)})
    return add_features(out)

FEATS = {"E": ["entropy"], "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"],
         "B+raw+vsize": ["log_B", "log_raw", "log_vsize"]}
ok = True
for fn, cols in FEATS.items():
    m = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, n_jobs=2,
                      random_state=42).fit(d[cols].to_numpy(), y)
    sub = d.iloc[:300]
    for r in [0.05, 0.25, 1, 8]:
        exact = max_score_over_interval(m, cols, sub, r, featurize)
        lo, up = entropy_bounds(sub.entropy.to_numpy(), sub.size_of_data.to_numpy(), r)
        def grid_max(G):
            s = np.full(len(sub), -np.inf)
            for a in np.linspace(0, 1, G):
                s = np.maximum(s, m.predict_proba(featurize(sub, r, lo + a * (up - lo))[cols].to_numpy())[:, 1])
            return s
        g11, dense = grid_max(11), grid_max(4001)
        never_looser = np.all(exact >= g11 - 1e-7)
        matches_dense = np.all(exact >= dense - 1e-7)
        n_more_strict = int((exact > g11 + 1e-7).sum())
        ok &= never_looser and matches_dense
        print(f"{fn:12s} r={r:<5} exact>=grid11: {never_looser}  exact>=dense: {matches_dense}  "
              f"sections where the 11-point grid underestimates the max score: {n_more_strict}/{len(sub)}")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
