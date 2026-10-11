"""Two further padding attacks, with the exact check of exact_certificate.py.

A  Padding with bytes of benign-looking entropy H(r) instead of one repeated value. By Proposition 1 the new
   entropy lies in [lam*H + (1-lam)*H(r), lam*H + (1-lam)*H(r) + h(lam)] for any section content.
   H(r) in {0 (one repeated value, as in the main analysis), 6.0, 6.25, 6.5} bits/byte.
B  Growing variant restricted to the slack left by the section alignment: k <= align_up(vsize, 0x1000) - vsize,
   so that the enlarged section still ends before the next one in memory (alignment of 4 KiB assumed).
C  Fixed variant kept below a simple anomaly rule: raw size may exceed virtual size by at most 4096 bytes
   (larger excesses occur in at most 0.1% of the files of either dataset).

Both on the PE Section Headers data (XGBoost, 10-fold CV, section level) and on the EMBER temporal split.
    python extended/padding_variants.py pe_section_headers.csv ember_first_sections.csv
Output: results_ext/x5_padding_variants.csv
"""
import os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exact_certificate import hb, split_values, candidate_entropies

warnings.filterwarnings("ignore")
SEED, FOLDS, FPR = 42, 10, 0.01
PE = sys.argv[1] if len(sys.argv) > 1 else "pe_section_headers.csv"
EMB = sys.argv[2] if len(sys.argv) > 2 else "ember_first_sections.csv"
RATIOS = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]
HR = [0.0, 6.0, 6.25, 6.5]
ALIGN = 4096
FEATS = {"E": ["entropy"], "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"]}
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

def add_features(x):
    x["log_raw"] = np.log1p(x.size_of_data); x["log_vsize"] = np.log1p(x.virtual_size)
    x["log_ratio"] = x.log_vsize - x.log_raw; x["log_B"] = np.log1p(x.size_of_data * x.entropy / 8.0)
    return x

def xgb(s):
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         eval_metric="logloss", n_jobs=2, random_state=s, tree_method="hist")

def max_score(model, cols, lo, up, newraw, newvs):
    """Exact maximum of the score over entropies in [lo, up], sizes fixed to newraw / newvs."""
    owner, he = candidate_entropies(split_values(model, cols), lo, up, newraw)
    X = add_features(pd.DataFrame({"entropy": he, "size_of_data": newraw[owner], "virtual_size": newvs[owner]}))[cols]
    s = np.full(len(lo), -np.inf)
    np.maximum.at(s, owner, model.predict_proba(X.to_numpy())[:, 1])
    return s

def attack(models_for, d, det_idx, tau, cols):
    """Returns per-scenario boolean arrays (over det_idx) of certified evasion."""
    H = d.entropy.to_numpy(float); n = d.size_of_data.to_numpy(float); v = d.virtual_size.to_numpy(float)
    slack = np.ceil(v / ALIGN) * ALIGN - v
    out = {}
    def certified(idx, lam, Hr, k, vs_mode):
        m = models_for(idx)
        res = np.zeros(len(idx), bool)
        for mdl, sel in m:
            ii = idx[sel]
            lo = lam[sel] * H[ii] + (1 - lam[sel]) * Hr
            up = np.minimum(lo + hb(lam[sel]), 8.0)
            empty = n[ii] == 0
            lo = np.where(empty, H[ii], lo); up = np.where(empty, H[ii], up)
            newraw = n[ii] + k[sel]
            newvs = v[ii] + (k[sel] if vs_mode == "grow" else 0)
            res[sel] = max_score(mdl, cols, lo, up, newraw, newvs) <= tau
        return res
    idx = det_idx
    # A: ratios, both vsize variants, each H(r)
    for vs_mode in ["fixed", "grow"]:
        any_hr = np.zeros(len(idx), bool)
        for Hr in HR:
            ev = np.zeros(len(idx), bool)
            for r in RATIOS:
                k = n[idx] * r; lam = np.where(n[idx] > 0, n[idx] / (n[idx] + k), 1.0)
                ev |= certified(idx, lam, Hr, k, vs_mode)
            out[f"A: vsize {vs_mode}, H(r)={Hr}"] = ev; any_hr |= ev
        out[f"A: vsize {vs_mode}, best H(r)"] = any_hr
    # B: growing variant within the alignment slack
    any_b = np.zeros(len(idx), bool)
    for Hr in HR:
        ev = np.zeros(len(idx), bool)
        for frac in [0.25, 0.5, 1.0]:
            k = np.floor(slack[idx] * frac); lam = np.where(n[idx] + k > 0, n[idx] / np.maximum(n[idx] + k, 1), 1.0)
            ok = certified(idx, lam, Hr, k, "grow") & (k > 0)
            ev |= ok
        out[f"B: grow within slack, H(r)={Hr}"] = ev; any_b |= ev
    out["B: grow within slack, best H(r)"] = any_b
    # C: fixed variant kept below a simple anomaly rule (raw size > virtual size + 4096 flags the file)
    cap = np.maximum(0.0, v + ALIGN - n)
    any_c = np.zeros(len(idx), bool)
    for Hr in HR:
        ev = np.zeros(len(idx), bool)
        for frac in [0.25, 0.5, 1.0]:
            k = np.floor(cap[idx] * frac); lam = np.where(n[idx] + k > 0, n[idx] / np.maximum(n[idx] + k, 1), 1.0)
            ev |= certified(idx, lam, Hr, k, "fixed") & (k > 0)
        out[f"C: fixed below anomaly rule, H(r)={Hr}"] = ev; any_c |= ev
    out["C: fixed below anomaly rule, best H(r)"] = any_c
    return out, slack[idx], n[idx]

rows = []
# ---------------------------------------------------------------- PE Section Headers
KEY = ["entropy", "size_of_data", "virtual_size"]
raw = pd.read_csv(PE); df = raw.drop_duplicates()
c = df.groupby("hash").malware.nunique(); df = df[~df.hash.isin(c[c > 1].index)]
df = df.sort_values(["hash", "virtual_address"]).drop_duplicates("hash", keep="first").reset_index(drop=True)
df["t"] = df.groupby(KEY).ngroup(); g = df.groupby("t").malware.agg(["size", "sum"])
sec = df[~df.t.isin(g[(g["sum"] > 0) & (g["sum"] < g["size"])].index)].drop_duplicates("t").reset_index(drop=True)
add_features(sec); y = sec.malware.values
for fn, cols in FEATS.items():
    X = sec[cols].values
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y))
    p = np.zeros(len(y)); fold_of = np.zeros(len(y), int); models = []
    for f, (a, b) in enumerate(folds):
        m = xgb(SEED).fit(X[a], y[a]); p[b] = m.predict_proba(X[b])[:, 1]; fold_of[b] = f; models.append(m)
    tau = np.quantile(p[y == 0], 1 - FPR); det = np.where((p > tau) & (y == 1))[0]
    models_for = lambda idx: [(models[f], fold_of[idx] == f) for f in range(FOLDS)]
    res, slack, n = attack(models_for, sec, det, tau, cols)
    for k, ev in res.items():
        rows.append({"data": "PE Section Headers", "features": fn, "scenario": k, "detected": len(det),
                     "evaded": int(ev.sum()), "evasion": ev.mean(), "TPR after": (len(det) - ev.sum()) / (y == 1).sum()})
    rows.append({"data": "PE Section Headers", "features": fn, "scenario": "slack: share of detected with slack>0, median slack/raw",
                 "detected": len(det), "evaded": int((slack > 0).sum()), "evasion": (slack > 0).mean(),
                 "TPR after": float(np.median(slack[n > 0] / n[n > 0]))})
    log("PE", fn)

# ---------------------------------------------------------------- EMBER temporal split
if os.path.exists(EMB):
    e = pd.read_csv(EMB, keep_default_na=False, na_values=[""]).rename(columns={
        "first_entropy": "entropy", "first_size": "size_of_data", "first_vsize": "virtual_size", "label": "malware"})
    add_features(e)
    tr, te = e[e.subset == "train"], e[e.subset == "test"].reset_index(drop=True); yt = te.malware.values
    for fn, cols in FEATS.items():
        m = xgb(SEED).fit(tr[cols].values, tr.malware.values); p = m.predict_proba(te[cols].values)[:, 1]
        tau = np.quantile(p[yt == 0], 1 - FPR); det = np.where((p > tau) & (yt == 1))[0]
        res, slack, n = attack(lambda idx: [(m, np.ones(len(idx), bool))], te, det, tau, cols)
        for k, ev in res.items():
            rows.append({"data": "EMBER temporal", "features": fn, "scenario": k, "detected": len(det),
                         "evaded": int(ev.sum()), "evasion": ev.mean(), "TPR after": (len(det) - ev.sum()) / (yt == 1).sum()})
        rows.append({"data": "EMBER temporal", "features": fn, "scenario": "slack: share of detected with slack>0, median slack/raw",
                     "detected": len(det), "evaded": int((slack > 0).sum()), "evasion": (slack > 0).mean(),
                     "TPR after": float(np.median(slack[n > 0] / n[n > 0]))})
        log("EMBER", fn)
os.makedirs("results_ext", exist_ok=True)
out = pd.DataFrame(rows); out.to_csv("results_ext/x5_padding_variants.csv", index=False)
pd.set_option("display.width", 250); log("\n", out.round(3).to_string())
