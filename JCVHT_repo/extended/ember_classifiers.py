"""EMBER 2018: classifiers, ablation, ROC curves and DeLong tests on distinct first sections.

Same models and feature sets as the PE Section Headers analysis (DT depth 2, RF 100 trees, XGBoost 300 trees).
Section-level data: distinct first sections of the EMBER training split (identical entropy, raw size and
virtual size merged), sections occurring in both classes removed. Stratified 5-fold cross-validation.
    python extended/ember_classifiers.py ember_first_sections.csv
Outputs: results_ember/r9_*.csv and results_ember/r9_oof_scores.npz
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED, FOLDS = 42, 5
IN = sys.argv[1] if len(sys.argv) > 1 else "ember_first_sections.csv"
OUT = "results_ember"; os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

d = pd.read_csv(IN, keep_default_na=False, na_values=[""])
d = d.rename(columns={"first_entropy": "entropy", "first_size": "size_of_data", "first_vsize": "virtual_size", "label": "malware"})
tr = d[d.subset == "train"].copy()
KEY = ["entropy", "size_of_data", "virtual_size"]
tr["tuple_id"] = tr.groupby(KEY).ngroup()
g = tr.groupby("tuple_id").malware.agg(["size", "sum"])
mixed = g[(g["sum"] > 0) & (g["sum"] < g["size"])].index
sec = tr[~tr.tuple_id.isin(mixed)].drop_duplicates("tuple_id").reset_index(drop=True)
sec["log_raw"] = np.log1p(sec.size_of_data); sec["log_vsize"] = np.log1p(sec.virtual_size)
sec["log_ratio"] = sec.log_vsize - sec.log_raw
y = sec.malware.values
counts = pd.Series({"sections": len(sec), "malicious": int(y.sum()), "benign": int((y == 0).sum()),
                    "mixed sections removed": len(mixed)})
counts.to_csv(f"{OUT}/r9_section_counts.csv"); log("sections", counts.to_dict())

FEATS = {"E": ["entropy"], "S": ["log_raw", "log_vsize", "log_ratio"],
         "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"],
         "E+raw": ["entropy", "log_raw"], "E+vsize": ["entropy", "log_vsize"], "E+ratio": ["entropy", "log_ratio"]}
MODELS = {"DT": lambda s: DecisionTreeClassifier(max_depth=2, random_state=s),
          "RF": lambda s: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=2, random_state=s),
          "XGBoost": lambda s: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                             eval_metric="logloss", n_jobs=2, random_state=s, tree_method="hist")}
def tpr_at(y, p, f):
    fpr, tpr, _ = roc_curve(y, p); return tpr[fpr <= f].max()
folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
OOF = {}; rows = []
plan = [(m, f) for m in MODELS for f in ["E", "S", "E+S"]] + [(m, f) for m in ["RF", "XGBoost"] for f in ["E+raw", "E+vsize", "E+ratio"]]
for mn, fn in plan:
    X = sec[FEATS[fn]].values; p = np.zeros(len(y))
    for a, b in folds:
        m = MODELS[mn](SEED).fit(X[a], y[a]); p[b] = m.predict_proba(X[b])[:, 1]
    OOF[(mn, fn)] = p
    rows.append({"model": mn, "features": fn, "Acc": accuracy_score(y, p >= 0.5), "F1": f1_score(y, p >= 0.5),
                 "AUC": roc_auc_score(y, p), "TPR@1%FPR": tpr_at(y, p, 0.01), "TPR@5%FPR": tpr_at(y, p, 0.05),
                 "share of benign at max benign score": float((p[y == 0] >= p[y == 0].max()).mean())})
    log(mn, fn, round(rows[-1]["AUC"], 3))
res = pd.DataFrame(rows); res.to_csv(f"{OUT}/r9_classifiers.csv", index=False)
log("\n", res.round(3).to_string())

def _midrank(x):
    j = np.argsort(x, kind="mergesort"); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]: k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t; return out
def delong(y, p1, p2):
    m, n = (y == 1).sum(), (y == 0).sum(); aucs, V10, V01 = [], [], []
    for p in (p1, p2):
        P, N = p[y == 1], p[y == 0]
        tx, ty, tz = _midrank(P), _midrank(N), _midrank(np.concatenate([P, N]))
        aucs.append(tz[:m].sum() / m / n - (m + 1) / 2 / n)
        V10.append((tz[:m] - tx) / n); V01.append(1 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(V10)) / m + np.cov(np.vstack(V01)) / n
    z = (aucs[1] - aucs[0]) / np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    return aucs[0], aucs[1], z, 2 * norm.sf(abs(z))
t = []
for mn in ["RF", "XGBoost"]:
    a1, a2, z, p = delong(y, OOF[(mn, "E")], OOF[(mn, "E+S")])
    t.append({"model": mn, "AUC E": a1, "AUC E+S": a2, "z": z, "p": p})
t = pd.DataFrame(t); t.to_csv(f"{OUT}/r9_delong.csv", index=False); log("\n", t.to_string())
np.savez_compressed(f"{OUT}/r9_oof_scores.npz", y=y, **{f"{k[0]}_{k[1]}": v for k, v in OOF.items() if k[0] == "XGBoost" and k[1] in ("E", "S", "E+S")})
log("done")
