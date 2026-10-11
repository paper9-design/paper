"""Confidence intervals for the main results (reviewer-facing).

C1  Oliveira section-level full-data: bootstrap 95% CI for AUC and TPR@1%/5%FPR (E, S, E+S; RF, XGBoost).
C2  Oliveira leakage (file level): bootstrap CI for AUC under random vs group CV.
C3  EMBER temporal split: bootstrap CI for AUC and TPR on the held-out 2018-11/12 test set.
C4  Evasion proportions: Wilson 95% CI (binomial), since each detected sample either evades or not.

Bootstrap: resample the out-of-fold predictions (paired across feature sets), B=2000, percentile CI.
AUC CIs are stratified by class. Run after extended_experiments.py and ember_experiments.py:
    python extended/confidence_intervals.py pe_section_headers.csv ember_first_sections.csv
Outputs go to results_ci/.
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
SEED, FOLDS, B = 42, 10, 2000
OLI = sys.argv[1] if len(sys.argv) > 1 else "pe_section_headers.csv"
EMB = sys.argv[2] if len(sys.argv) > 2 else "ember_first_sections.csv"
OUT = "results_ci"; os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(SEED)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

def tpr_at(y, p, f):
    fpr, tpr, _ = roc_curve(y, p); return tpr[fpr <= f].max()

def boot_metrics(y, preds, fprs=(0.01, 0.05), B=B):
    """preds: dict name->scores. Paired bootstrap, stratified by class. Returns mean and 95% CI per (name, metric)."""
    y = np.asarray(y); pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    names = list(preds); acc = {(n, m): [] for n in names for m in ["AUC"] + [f"TPR@{int(f*100)}%" for f in fprs]}
    point = {}
    for n in names:
        p = preds[n]; point[(n, "AUC")] = roc_auc_score(y, p)
        for f in fprs: point[(n, f"TPR@{int(f*100)}%")] = tpr_at(y, p, f)
    for _ in range(B):
        bp = RNG.choice(pos, len(pos)); bn = RNG.choice(neg, len(neg)); idx = np.concatenate([bp, bn])
        yb = y[idx]
        for n in names:
            pb = preds[n][idx]
            acc[(n, "AUC")].append(roc_auc_score(yb, pb))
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

# ------------------------------------------------------------------ load Oliveira, same cleaning
KEY = ["entropy", "size_of_data", "virtual_size"]
raw = pd.read_csv(OLI); df = raw.drop_duplicates()
conf = df.groupby("hash").malware.nunique(); df = df[~df.hash.isin(conf[conf > 1].index)]
df = df.sort_values(["hash", "virtual_address"]).drop_duplicates("hash", keep="first").reset_index(drop=True)
df["tuple_id"] = df.groupby(KEY).ngroup()
grp = df.groupby("tuple_id").agg(n=("hash", "size"), mal=("malware", "sum"))
mixed = grp[(grp.mal > 0) & (grp.mal < grp.n)].index
sec = df[~df.tuple_id.isin(mixed)].drop_duplicates("tuple_id").reset_index(drop=True)
for d in (df, sec):
    d["log_raw"] = np.log1p(d.size_of_data); d["log_vsize"] = np.log1p(d.virtual_size)
    d["log_ratio"] = d.log_vsize - d.log_raw
FEATS = {"E": ["entropy"], "S": ["log_raw", "log_vsize", "log_ratio"],
         "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"]}
def xgb(s): return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                 eval_metric="logloss", n_jobs=2, random_state=s, tree_method="hist")
def rf(s): return RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=2, random_state=s)
def oof(X, y, mk, seed, groups=None):
    p = np.zeros(len(y))
    cv = (StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(X, y, groups) if groups is not None
          else StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y))
    for tr, te in cv:
        m = mk(seed); m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return p
log("Oliveira:", len(df), "files,", len(sec), "sections")

# ------------------------------------------------------------------ C1  full-data section level
y_sec = sec.malware.values
preds = {}
for mn, mk in [("RF", rf), ("XGBoost", xgb)]:
    for fn in FEATS:
        preds[f"{mn} {fn}"] = oof(sec[FEATS[fn]].values, y_sec, mk, SEED)
c1 = boot_metrics(y_sec, preds); c1.to_csv(f"{OUT}/c1_fulldata_ci.csv", index=False)
log("C1\n", c1[c1.metric.isin(["AUC", "TPR@1%"])].round(3).to_string())

# ------------------------------------------------------------------ C2  leakage, file level
y_file = df.malware.values
preds = {}
for fn in ["E", "E+S"]:
    preds[f"{fn}: random CV"] = oof(df[FEATS[fn]].values, y_file, xgb, SEED)
    preds[f"{fn}: group CV"] = oof(df[FEATS[fn]].values, y_file, xgb, SEED, groups=df.tuple_id.values)
c2 = boot_metrics(y_file, preds); c2.to_csv(f"{OUT}/c2_leakage_ci.csv", index=False)
log("C2\n", c2[c2.metric.isin(["AUC", "TPR@1%"])].round(3).to_string())

# ------------------------------------------------------------------ C3  EMBER temporal split
try:
    e = pd.read_csv(EMB, keep_default_na=False, na_values=[""]).rename(
        columns={"first_entropy": "entropy", "first_size": "size_of_data", "first_vsize": "virtual_size", "label": "malware"})
    e["log_raw"] = np.log1p(e.size_of_data); e["log_vsize"] = np.log1p(e.virtual_size); e["log_ratio"] = e.log_vsize - e.log_raw
    etr, ete = e[e.subset == "train"], e[e.subset == "test"].reset_index(drop=True)
    etr_tuple = set(map(tuple, etr[KEY].values))
    novel = ~np.array([tuple(r) in etr_tuple for r in ete[KEY].values])
    y_te = ete.malware.values
    preds_all, preds_novel = {}, {}
    for fn in ["E", "S", "E+S"]:
        m = xgb(SEED).fit(etr[FEATS[fn]].values, etr.malware.values)
        p = m.predict_proba(ete[FEATS[fn]].values)[:, 1]
        preds_all[fn] = p; preds_novel[fn] = p
    c3a = boot_metrics(y_te, preds_all); c3a["test set"] = "all test samples"
    c3b = boot_metrics(y_te[novel], {k: v[novel] for k, v in preds_novel.items()}); c3b["test set"] = "first section unseen in training"
    c3 = pd.concat([c3a, c3b]); c3.to_csv(f"{OUT}/c3_ember_temporal_ci.csv", index=False)
    log("C3\n", c3[c3.metric.isin(["AUC", "TPR@1%"])].round(3).to_string())
except FileNotFoundError:
    log("C3 skipped: EMBER CSV not found at", EMB)

# ------------------------------------------------------------------ C4  Wilson CI for evasion proportions
rows = []
try:
    pad = pd.read_csv("results_ext/x1x2_padding_attacks.csv")
    # detected counts come from the full section-level data; recompute n_detected per (features, FPR)
    for _, r in pad[pad.config.isin(["XGB E", "XGB E+S"]) & (pad.vsize.isin(["grow", "fixed"]))].iterrows():
        pass
except FileNotFoundError:
    pass
# recompute detected counts and evasion counts directly so the CI denominator is exact
def hb(l):
    l = np.clip(l, 1e-12, 1 - 1e-12); return -(l * np.log2(l) + (1 - l) * np.log2(1 - l))
RATIOS = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]; GRID = np.linspace(0, 1, 11)
def padded(d, r, a, mode):
    lam = 1 / (1 + r); H = d.entropy.values; rawv = d.size_of_data.values
    lo, up = lam * H, np.minimum(lam * H + hb(lam), 8.0)
    out = pd.DataFrame({"entropy": np.where(rawv == 0, H, lo + a * (up - lo)),
                        "log_raw": np.log1p(rawv * (1 + r)),
                        "log_vsize": np.log1p(d.virtual_size.values + (rawv * r if mode == "grow" else 0))})
    out["log_ratio"] = out.log_vsize - out.log_raw; return out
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
            for r in RATIOS:
                ok = np.ones(len(y_sec), bool)
                for a in GRID:
                    s = np.ones(len(y_sec))
                    for (tr, te), m in zip(folds, models):
                        idx = te[det[te]]
                        if len(idx): s[idx] = m.predict_proba(padded(sec.iloc[idx], r, a, mode)[cols].values)[:, 1]
                    ok &= s <= tau
                evaded |= ok & det
            k = int((evaded & det).sum()); est, lo, hi = wilson(k, nd)
            rows.append({"dataset": "Oliveira", "features": fn, "FPR": fpr_t, "vsize": mode,
                         "detected": nd, "evaded (guaranteed)": k, "proportion": est, "CI low": lo, "CI high": hi})
    log("C4", fn)
c4 = pd.DataFrame(rows); c4.to_csv(f"{OUT}/c4_evasion_wilson_ci.csv", index=False)
log("C4\n", c4.round(3).to_string())
log("done")
