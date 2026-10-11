"""Confidence intervals, Oliveira dataset only (C2 leakage, C4 evasion). Lean, no EMBER load.
    python extended/ci_oliveira.py pe_section_headers.csv
Outputs added to results_ci/.  C1 is produced by confidence_intervals.py; C3 (EMBER, n=200k) has
negligible CI width (<0.003) and is reported as point estimates in results_ember/.
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier
from exact_certificate import entropy_bounds, certified_evasion

warnings.filterwarnings("ignore")
SEED, FOLDS, B = 42, 10, 1000
OLI = sys.argv[1] if len(sys.argv) > 1 else "pe_section_headers.csv"
OUT = "results_ci"; os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(SEED); T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
def tpr_at(y, p, f):
    fpr, tpr, _ = roc_curve(y, p); return tpr[fpr <= f].max()
def boot_metrics(y, preds, fprs=(0.01, 0.05)):
    y = np.asarray(y); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    names = list(preds); mets = ["AUC"] + [f"TPR@{int(f*100)}%" for f in fprs]
    acc = {(n, m): [] for n in names for m in mets}; point = {}
    for n in names:
        point[(n, "AUC")] = roc_auc_score(y, preds[n])
        for f in fprs: point[(n, f"TPR@{int(f*100)}%")] = tpr_at(y, preds[n], f)
    for _ in range(B):
        idx = np.concatenate([RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))]); yb = y[idx]
        for n in names:
            pb = preds[n][idx]; acc[(n, "AUC")].append(roc_auc_score(yb, pb))
            for f in fprs: acc[(n, f"TPR@{int(f*100)}%")].append(tpr_at(yb, pb, f))
    rows = []
    for (n, m), v in acc.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append({"model/features": n, "metric": m, "estimate": point[(n, m)], "CI low": lo, "CI high": hi})
    return pd.DataFrame(rows)
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan, np.nan)
    p = k / n; d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return p, c - h, c + h

KEY = ["entropy", "size_of_data", "virtual_size"]
raw = pd.read_csv(OLI); df = raw.drop_duplicates()
conf = df.groupby("hash").malware.nunique(); df = df[~df.hash.isin(conf[conf > 1].index)]
df = df.sort_values(["hash", "virtual_address"]).drop_duplicates("hash", keep="first").reset_index(drop=True)
df["tuple_id"] = df.groupby(KEY).ngroup()
grp = df.groupby("tuple_id").agg(n=("hash", "size"), mal=("malware", "sum"))
mixed = grp[(grp.mal > 0) & (grp.mal < grp.n)].index
sec = df[~df.tuple_id.isin(mixed)].drop_duplicates("tuple_id").reset_index(drop=True)
for d in (df, sec):
    d["log_raw"] = np.log1p(d.size_of_data); d["log_vsize"] = np.log1p(d.virtual_size); d["log_ratio"] = d.log_vsize - d.log_raw
FEATS = {"E": ["entropy"], "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"]}
def xgb(s): return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 eval_metric="logloss", n_jobs=2, random_state=s, tree_method="hist")
def oof(X, y, seed, groups=None):
    p = np.zeros(len(y))
    cv = (StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(X, y, groups) if groups is not None
          else StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y))
    for tr, te in cv:
        m = xgb(seed); m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return p
y_sec = sec.malware.values; log("sections", len(sec))

# C2 leakage (file level)
y_file = df.malware.values; preds = {}
for fn in ["E", "E+S"]:
    preds[f"{fn}: random CV"] = oof(df[FEATS[fn]].values, y_file, SEED)
    preds[f"{fn}: group CV"] = oof(df[FEATS[fn]].values, y_file, SEED, groups=df.tuple_id.values)
    log("C2 oof", fn)
c2 = boot_metrics(y_file, preds); c2.to_csv(f"{OUT}/c2_leakage_ci.csv", index=False)
log("C2\n", c2[c2.metric.isin(["AUC", "TPR@1%"])].round(3).to_string())

# C4 evasion proportions, Wilson CI
def hb(l):
    l = np.clip(l, 1e-12, 1 - 1e-12); return -(l * np.log2(l) + (1 - l) * np.log2(1 - l))
RATIOS = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]
def padded_at(d, r, He, mode):
    rawv = d.size_of_data.values
    out = pd.DataFrame({"entropy": He,
                        "log_raw": np.log1p(rawv * (1 + r)),
                        "log_vsize": np.log1p(d.virtual_size.values + (rawv * r if mode == "grow" else 0))})
    out["log_ratio"] = out.log_vsize - out.log_raw; return out
rows = []
for fn in ["E", "E+S"]:
    cols = FEATS[fn]; X = sec[cols].values
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y_sec))
    p = np.zeros(len(y_sec)); models = []
    for tr, te in folds:
        m = xgb(SEED).fit(X[tr], y_sec[tr]); p[te] = m.predict_proba(X[te])[:, 1]; models.append(m)
    for fpr_t in [0.01, 0.05]:
        tau = np.quantile(p[y_sec == 0], 1 - fpr_t); det = (p > tau) & (y_sec == 1); nd = int(det.sum())
        for mode in ["grow", "fixed"]:
            evaded = np.zeros(len(y_sec), bool)
            feat = lambda rows, r, He, mode=mode: padded_at(rows, r, He, mode)
            for r in RATIOS:   # exact check over the whole entropy interval (exact_certificate.py)
                ok = np.zeros(len(y_sec), bool)
                for (tr, te), m in zip(folds, models):
                    idx = te[det[te]]
                    if len(idx): ok[idx] = certified_evasion(m, cols, sec.iloc[idx], r, tau, feat)
                evaded |= ok & det
            k = int((evaded & det).sum()); est, lo, hi = wilson(k, nd)
            rows.append({"features": fn, "FPR": fpr_t, "vsize": mode, "detected": nd,
                         "evaded (guaranteed)": k, "proportion": est, "CI low": lo, "CI high": hi})
    log("C4", fn)
c4 = pd.DataFrame(rows); c4.to_csv(f"{OUT}/c4_evasion_wilson_ci.csv", index=False)
log("C4\n", c4.round(3).to_string()); log("done")
