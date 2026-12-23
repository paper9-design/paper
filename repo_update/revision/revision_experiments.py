"""Experiments added in the JCVHT revision (reviewer comments R1.1, R1.2, R1.3, R3).

V1  Overlap of feature vectors and of entropy values; entropy-value grouping for the E model (R1.1);
    characterisation of the largest EMBER group and Fig. 2 medians without the 7.9-8.0 spike (R3).
V2  Main evaluation: stratified group k-fold on ALL files, identical feature vectors kept in one fold,
    vectors occurring in both classes retained (R1.2). Reported
      (a) file-weighted: model trained on all files, metrics over files;
      (b) per distinct vector: one record per (vector, label) pair, cross-class vectors kept as two
          records in the same group, model trained and evaluated on these records.
    DT, RF, XGBoost x E, S, E+S. Group-level bootstrap intervals (resampling whole groups).
V3  Operating points with thresholds chosen on training-only validation data and frozen (R1.3):
      PE Section Headers: inside each outer training fold, a grouped 80/20 split; model fit on the 80%,
      threshold = (1 - target FPR) quantile of the benign validation scores; applied unchanged to the test fold.
      EMBER: model fit on the training split minus the validation months, threshold on benign validation
      files, frozen and applied to all test files and to the seen / unseen subgroups.
    Reported: class counts, FP, TP, achieved FPR, achieved TPR.
V4  Padding attacks (single repeated byte, both virtual-size variants; benign-looking padding; within the
    alignment slack; below the 4 KiB raw/virtual rule; adversarial training) with the frozen thresholds of V3.

Usage
    python -I revision_experiments.py pe_section_headers.csv ember_first_sections.csv OUTDIR [--val temporal|random|random-ungrouped]
Either CSV may be given as "-" to skip that dataset. --val only affects the EMBER part of V3/V4; the paper uses
--val random-ungrouped (stratified random 20% of the training split) and reports the temporal variant in the text.
"""
import os, sys, time, json, argparse, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("pe"); ap.add_argument("ember"); ap.add_argument("out")
ap.add_argument("--val", default="temporal", choices=["temporal", "random", "random-ungrouped"])
ap.add_argument("--quick", action="store_true", help="smaller models and fewer resamples (smoke test)")
ap.add_argument("--only", default="V1,V2,V3,V4")
ap.add_argument("--jobs", type=int, default=4)
A = ap.parse_args()
ONLY = set(A.only.split(","))
OUT = A.out; os.makedirs(OUT, exist_ok=True)
SEED = 42
NBOOT_PE, NBOOT_EMB = (50, 20) if A.quick else (1000, 200)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)
def save(df, name):
    df.to_csv(os.path.join(OUT, name), index=False); log("saved", name)

KEY = ["entropy", "size_of_data", "virtual_size"]
FEATS = {"E": ["entropy"], "S": ["log_raw", "log_vsize", "log_ratio"],
         "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"],
         "B+raw+vsize": ["log_B", "log_raw", "log_vsize"]}
RATIOS = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]
HR = [0.0, 6.0, 6.25, 6.5]
ALIGN = 4096
TARGETS = [0.01, 0.05]

def add_features(x):
    x["log_raw"] = np.log1p(x.size_of_data); x["log_vsize"] = np.log1p(x.virtual_size)
    x["log_ratio"] = x.log_vsize - x.log_raw
    x["log_B"] = np.log1p(x.size_of_data * x.entropy / 8.0)
    return x

# ------------------------------------------------------------------ models (hyper-parameters as in the paper)
def make(model, seed, mono=0):
    n = 30 if A.quick else None
    if model == "DT":
        return DecisionTreeClassifier(max_depth=2, random_state=seed)
    if model == "RF":
        return RandomForestClassifier(n_estimators=n or 100, min_samples_leaf=2, n_jobs=A.jobs, random_state=seed)
    kw = dict(n_estimators=n or 300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss",
              n_jobs=A.jobs, random_state=seed, tree_method="hist")
    if mono: kw["monotone_constraints"] = "(" + ",".join(["1"] * mono) + ")"
    return XGBClassifier(**kw)

def score(m, X): return m.predict_proba(X)[:, 1]

def tpr_at(y, p, f):
    fpr, tpr, _ = roc_curve(y, p); return tpr[fpr <= f].max()

def metr(y, p, w=None):
    if w is None:
        return {"AUC": roc_auc_score(y, p), "TPR@1%FPR": tpr_at(y, p, 0.01), "TPR@5%FPR": tpr_at(y, p, 0.05)}
    fpr, tpr, _ = roc_curve(y, p, sample_weight=w)
    return {"AUC": roc_auc_score(y, p, sample_weight=w), "TPR@1%FPR": tpr[fpr <= 0.01].max(),
            "TPR@5%FPR": tpr[fpr <= 0.05].max()}

def group_boot(y, p, g, nboot, seed=0, extra=None):
    """Bootstrap over groups: resample whole groups with replacement. Returns 2.5/97.5 percentiles of
    AUC and TPR@1%FPR (and of the AUC difference with `extra` scores, if given)."""
    rng = np.random.default_rng(seed)
    codes, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable"); starts = np.searchsorted(inv[order], np.arange(len(codes)))
    ends = np.append(starts[1:], len(inv))
    res = []
    for _ in range(nboot):
        pick = rng.integers(0, len(codes), len(codes))
        cnt = np.bincount(pick, minlength=len(codes))           # multiplicity of each group
        w = cnt[inv].astype(float)                               # weight of each record
        keep = w > 0
        yy, pp, ww = y[keep], p[keep], w[keep]
        if yy.min() == yy.max(): continue
        r = metr(yy, pp, ww)
        row = [r["AUC"], r["TPR@1%FPR"]]
        if extra is not None:
            row.append(r["AUC"] - roc_auc_score(yy, extra[keep], sample_weight=ww))
        res.append(row)
    res = np.array(res)
    q = np.percentile(res, [2.5, 97.5], axis=0)
    out = {"AUC lo": q[0, 0], "AUC hi": q[1, 0], "TPR@1% lo": q[0, 1], "TPR@1% hi": q[1, 1]}
    if extra is not None:
        out.update({"dAUC lo": q[0, 2], "dAUC hi": q[1, 2], "P(dAUC<=0)": float((res[:, 2] <= 0).mean())})
    return out

import pickle, hashlib
_SPLITS = {}
def grouped_splits(y, groups, folds, seed):
    key = (len(y), int(y.sum()), folds, seed, hashlib.md5(np.ascontiguousarray(groups).tobytes()).hexdigest())
    if key not in _SPLITS:
        _SPLITS[key] = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    return _SPLITS[key]

CACHE_F = os.path.join(OUT, "cache_oof.pkl")
CACHE = pickle.load(open(CACHE_F, "rb")) if os.path.exists(CACHE_F) else {}
def cached(key, fn):
    if key not in CACHE:
        CACHE[key] = fn(); pickle.dump(CACHE, open(CACHE_F, "wb"))
    return CACHE[key]

def oof_grouped(X, y, groups, model, folds, seed, mono=0):
    p = np.zeros(len(y)); fold_of = np.zeros(len(y), int)
    for f, (tr, te) in enumerate(grouped_splits(y, groups, folds, seed)):
        m = make(model, seed, mono).fit(X[tr], y[tr]); p[te] = score(m, X[te]); fold_of[te] = f
    return p, fold_of

# ------------------------------------------------------------------ exact padding check (from padding_variants.py)
def hb(l):
    l = np.clip(l, 1e-12, 1 - 1e-12); return -(l * np.log2(l) + (1 - l) * np.log2(1 - l))

def split_values(model, cols):
    booster = model.get_booster()
    names = booster.feature_names or [f"f{i}" for i in range(len(cols))]
    fmap = dict(zip(names, cols))
    t = booster.trees_to_dataframe(); t = t[t.Feature != "Leaf"]; col = t.Feature.map(fmap)
    return {c: np.unique(t.loc[col == c, "Split"].to_numpy(float)) for c in ("entropy", "log_B") if c in cols}

def candidate_entropies(thr, lo, up, newraw):
    t_e = thr.get("entropy", np.empty(0)); t_b = thr.get("log_B", np.empty(0))
    owner, vals = [], []
    for i in range(len(lo)):
        a, b = lo[i], up[i]
        pts = [np.array([a, b])]
        if len(t_e): pts.append(t_e[(t_e > a) & (t_e < b)])
        if len(t_b) and newraw[i] > 0:
            h = 8.0 * np.expm1(t_b) / newraw[i]; pts.append(h[(h > a) & (h < b)])
        pp = np.unique(np.concatenate(pts))
        if len(pp) > 1: pp = np.concatenate([pp, (pp[:-1] + pp[1:]) / 2])
        owner.append(np.full(len(pp), i)); vals.append(pp)
    return np.concatenate(owner), np.concatenate(vals)

def max_score(model, cols, lo, up, newraw, newvs):
    owner, he = candidate_entropies(split_values(model, cols), lo, up, newraw)
    X = add_features(pd.DataFrame({"entropy": he, "size_of_data": newraw[owner], "virtual_size": newvs[owner]}))[cols]
    s = np.full(len(lo), -np.inf); np.maximum.at(s, owner, score(model, X.to_numpy())); return s

def attack(model, cols, d, tau):
    """Certified evasion for every row of d (all assumed detected by `model` at threshold tau).
    Returns dict scenario -> boolean array."""
    H = d.entropy.to_numpy(float); n = d.size_of_data.to_numpy(float); v = d.virtual_size.to_numpy(float)
    slack = np.ceil(v / ALIGN) * ALIGN - v
    def cert(lam, Hr, k, mode):
        lo = lam * H + (1 - lam) * Hr; up = np.minimum(lo + hb(lam), 8.0)
        empty = n == 0; lo = np.where(empty, H, lo); up = np.where(empty, H, up)
        return max_score(model, cols, lo, up, n + k, v + (k if mode == "grow" else 0)) <= tau
    out = {}
    for mode in ["fixed", "grow"]:
        best = np.zeros(len(d), bool)
        for Hr in HR:
            ev = np.zeros(len(d), bool)
            for r in RATIOS:
                k = n * r; lam = np.where(n > 0, n / (n + k), 1.0); ev |= cert(lam, Hr, k, mode)
            out[f"vsize {mode}, H(r)={Hr}"] = ev; best |= ev
        out[f"vsize {mode}, best H(r)"] = best
    for name, cap, mode in [("grow within slack", slack, "grow"), ("fixed, raw <= virtual + 4 KiB", np.maximum(0.0, v + ALIGN - n), "fixed")]:
        best = np.zeros(len(d), bool)
        for Hr in HR:
            ev = np.zeros(len(d), bool)
            for frac in [0.25, 0.5, 1.0]:
                k = np.floor(cap * frac); lam = np.where(n + k > 0, n / np.maximum(n + k, 1), 1.0)
                ev |= cert(lam, Hr, k, mode) & (k > 0)
            best |= ev
        out[f"{name}, best H(r)"] = best
    return out

def adv_augment(rows, rng, modes):
    """One padded copy of every malicious training row: random ratio, random point of the entropy interval."""
    r = rng.choice(RATIOS, len(rows)); a = rng.uniform(0, 1, len(rows)); grow = rng.choice([m == "grow" for m in modes], len(rows))
    lam = 1 / (1 + r); H = rows.entropy.values; n = rows.size_of_data.values
    lo, up = lam * H, np.minimum(lam * H + hb(lam), 8.0); He = np.where(n == 0, H, lo + a * (up - lo))
    return add_features(pd.DataFrame({"entropy": He, "size_of_data": n * (1 + r),
                                      "virtual_size": rows.virtual_size.values + np.where(grow, n * r, 0)}))

# ------------------------------------------------------------------ loading
def load_pe(path):
    raw = pd.read_csv(path)
    df = raw.drop_duplicates()
    c = df.groupby("hash").malware.nunique(); df = df[~df.hash.isin(c[c > 1].index)]
    df = df.sort_values(["hash", "virtual_address"]).drop_duplicates("hash", keep="first").reset_index(drop=True)
    return add_features(df)

def load_ember(path):
    d = pd.read_csv(path, keep_default_na=False, na_values=[""]).rename(columns={
        "first_entropy": "entropy", "first_size": "size_of_data", "first_vsize": "virtual_size", "label": "malware"})
    d["first_name"] = d.first_name.fillna("").astype(str); d["avclass"] = d.avclass.fillna("").astype(str)
    d["appeared"] = d.appeared.astype(str)
    return add_features(d)

def ids(d):
    d["vec_id"] = d.groupby(KEY).ngroup()
    d["ent_id"] = d.groupby("entropy").ngroup()
    g = d.groupby("vec_id").malware.agg(["size", "sum"])
    d["mixed"] = d.vec_id.map((g["sum"] > 0) & (g["sum"] < g["size"]))
    return d

DATA = {}
if A.pe != "-":
    DATA["PE Section Headers"] = ids(load_pe(A.pe)); log("PE", DATA["PE Section Headers"].shape)
if A.ember != "-":
    e = ids(load_ember(A.ember)); DATA["EMBER 2018"] = e; log("EMBER", e.shape)

# ================================================================== V1  overlap, entropy-value grouping, spike
if "V1" in ONLY:
    rows = []
    for name, d in DATA.items():
        variants = [("full precision", d.entropy)]
        if name == "EMBER 2018": variants.append(("rounded to 3 decimals", d.entropy.round(3)))
        for vname, ent in variants:
            for kname, key in [("feature vector", [ent, d.size_of_data, d.virtual_size]), ("entropy value", [ent])]:
                gid = pd.DataFrame({f"k{i}": k for i, k in enumerate(key)}).groupby(
                    [f"k{i}" for i in range(len(key))]).ngroup()
                n = gid.map(gid.value_counts()); nm = gid.map(d.groupby(gid).malware.sum())
                for lab, cname in [(1, "malicious"), (0, "benign")]:
                    s = d.malware == lab
                    other = (nm if lab == 0 else n - nm)          # files of the other class with the same key
                    rows.append({"data": name, "entropy precision": vname, "key": kname, "class": cname,
                                 "files": int(s.sum()), "distinct keys": int(gid[s].nunique()),
                                 "share of files whose key occurs in another file": float((n[s] > 1).mean()),
                                 "share of files whose key occurs in the other class": float((other[s] > 0).mean()),
                                 "largest group": int(gid[s].value_counts().iloc[0])})
    v1 = pd.DataFrame(rows); save(v1, "v1_overlap.csv"); log("\n" + v1.round(3).to_string())

    # entropy-only model: groups of identical entropy values instead of identical vectors (file level)
    rows = []
    for name, d in DATA.items():
        dd = d if name != "EMBER 2018" else d[d.subset == "train"].reset_index(drop=True)
        folds = 10 if name != "EMBER 2018" else 5
        y = dd.malware.values
        for gname, g in [("identical vectors grouped", dd.vec_id.values), ("identical entropy values grouped", dd.ent_id.values)]:
            p, _ = oof_grouped(dd[FEATS["E"]].values, y, g, "XGB", folds, SEED)
            rows.append({"data": name, "features": "E", "grouping": gname, "groups": len(np.unique(g)), **metr(y, p)})
            log("V1 E grouping", name, gname)
    v1b = pd.DataFrame(rows); save(v1b, "v1_entropy_value_grouping.csv"); log("\n" + v1b.round(3).to_string())

    # EMBER: the largest malicious group and the 7.9-8.0 spike of Fig. 2
    if "EMBER 2018" in DATA:
        d = DATA["EMBER 2018"]
        mal = d[d.malware == 1]; top = mal.vec_id.value_counts().index[0]; g = d[d.vec_id == top]
        info = {"files": len(g), "malicious": int(g.malware.sum()), "distinct sha256": g.sha256.nunique(),
                "entropy": float(g.entropy.iloc[0]), "raw size": int(g.size_of_data.iloc[0]), "virtual size": int(g.virtual_size.iloc[0]),
                "first-section names": g.first_name.value_counts().head(5).to_dict(),
                "families": g.avclass.value_counts().head(5).to_dict(),
                "months": g.appeared.value_counts().sort_index().to_dict(),
                "n_sections": g.n_sections.value_counts().head(5).to_dict() if "n_sections" in g else None,
                "total_raw (distinct values)": int(g.total_raw.nunique()) if "total_raw" in g else None}
        json.dump(info, open(os.path.join(OUT, "v1_ember_largest_group.json"), "w"), indent=1, default=str)
        rows = []
        band = (d.entropy >= 7.9) & (d.entropy <= 8.0)
        for sub, m in [("all files", np.ones(len(d), bool)), ("without the largest malicious group", d.vec_id != top),
                       ("without the 7.9-8.0 bin", ~band)]:
            for lab, cname in [(0, "benign"), (1, "malicious")]:
                s = m & (d.malware == lab)
                rows.append({"subset": sub, "class": cname, "files": int(s.sum()), "median entropy": d.entropy[s].median(),
                             "share >= 7.2": float((d.entropy[s] >= 7.2).mean())})
            mm = m
            rows.append({"subset": sub, "class": "rank AUC of entropy", "files": int(mm.sum()),
                         "median entropy": roc_auc_score(d.malware[mm], d.entropy[mm])})
        sp = pd.DataFrame(rows); save(sp, "v1_ember_spike_medians.csv"); log("\n" + sp.round(4).to_string())
        band_info = d[band & (d.malware == 1)]
        log("7.9-8.0 malicious files:", len(band_info), "in largest group:", int((band_info.vec_id == top).sum()),
            "families:", band_info.avclass.value_counts().head(5).to_dict())

# ================================================================== V2  main evaluation (R1.2)
if "V2" in ONLY:
    rows, boots = [], []
    for name, d in DATA.items():
        dd = d if name != "EMBER 2018" else d[d.subset == "train"].reset_index(drop=True)
        if name == "EMBER 2018":   # cross-class flags within the training split, as in the paper
            gg = dd.groupby("vec_id").malware.agg(["size", "sum"])
            dd["mixed"] = dd.vec_id.map((gg["sum"] > 0) & (gg["sum"] < gg["size"]))
        folds = 10 if name != "EMBER 2018" else 5
        nboot = NBOOT_PE if name != "EMBER 2018" else NBOOT_EMB
        # (a) file-weighted
        y = dd.malware.values; g = dd.vec_id.values
        # (b) one record per (vector, label)
        db = dd.drop_duplicates(["vec_id", "malware"]).reset_index(drop=True); yb = db.malware.values; gb = db.vec_id.values
        designs = [("file-weighted", dd, y, g), ("per distinct vector", db, yb, gb)]
        for dname, D, Y, G in designs:
            P = {}
            for model in ["DT", "RF", "XGB"]:
                for fn in ["E", "S", "E+S"]:
                    p = cached(("V2", name, dname, model, fn, A.quick),
                               lambda: oof_grouped(D[FEATS[fn]].values, Y, G, model, folds, SEED)[0]); P[(model, fn)] = p
                    r = {"data": name, "design": dname, "records": len(Y), "malicious": int(Y.sum()),
                         "cross-class vectors": int(D[D.mixed].vec_id.nunique()), "model": model, "features": fn, **metr(Y, p)}
                    if dname == "file-weighted":
                        # same out-of-fold scores collapsed to one record per (vector, label)
                        k = D.assign(p=p).drop_duplicates(["vec_id", "malware"])
                        r.update({f"{m} (OOF collapsed per vector)": v for m, v in metr(k.malware.values, k.p.values).items()})
                    rows.append(r); log("V2", name, dname, model, fn, round(r["AUC"], 3))
            for model in ["RF", "XGB"]:
                b = group_boot(Y, P[(model, "E+S")], G, nboot, extra=P[(model, "E")])
                b2 = group_boot(Y, P[(model, "E")], G, nboot)
                boots.append({"data": name, "design": dname, "model": model, "features": "E+S", **b})
                boots.append({"data": name, "design": dname, "model": model, "features": "E", **b2})
        # sensitivity (current paper): distinct vectors, cross-class vectors removed, random stratified folds
        sec = dd[~dd.mixed].drop_duplicates("vec_id").reset_index(drop=True); ys = sec.malware.values
        for model in ["DT", "RF", "XGB"]:
            for fn in ["E", "S", "E+S"]:
                def run_sens():
                    p = np.zeros(len(ys))
                    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=SEED).split(sec, ys):
                        m = make(model, SEED).fit(sec[FEATS[fn]].values[tr], ys[tr]); p[te] = score(m, sec[FEATS[fn]].values[te])
                    return p
                p = cached(("V2sens", name, model, fn, A.quick), run_sens)
                rows.append({"data": name, "design": "sensitivity: distinct vectors, cross-class removed (v1 protocol)",
                             "records": len(ys), "malicious": int(ys.sum()), "cross-class vectors": 0,
                             "model": model, "features": fn, **metr(ys, p)})
        log("V2 done", name)
    v2 = pd.DataFrame(rows); save(v2, "v2_main_grouped.csv"); log("\n" + v2.round(3).to_string())
    save(pd.DataFrame(boots), "v2_group_bootstrap.csv")

# ================================================================== V3 + V4  frozen thresholds and padding (R1.3)
def op_rows(name, sub, feats, y, p, tau_by_t, extra=None):
    out = []
    for t, tau in tau_by_t.items():
        det = p > tau
        nb, nm = int((y == 0).sum()), int((y == 1).sum())
        fp, tp = int((det & (y == 0)).sum()), int((det & (y == 1)).sum())
        out.append({"data": name, "test set": sub, "features": feats, "target FPR": t, "benign": nb, "malicious": nm,
                    "FP": fp, "TP": tp, "achieved FPR": fp / max(nb, 1), "achieved TPR": tp / max(nm, 1),
                    "ROC AUC": roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan,
                    "ROC TPR at target (descriptive)": tpr_at(y, p, t) if 0 < y.mean() < 1 else np.nan, **(extra or {})})
    return out

CFGS = [("E", 0), ("S", 0), ("E+S", 0), ("B+raw+vsize", 0), ("B+raw+vsize", 3)]
def cfgname(fn, mono): return fn + (" (monotone)" if mono else "")

if "V3" in ONLY or "V4" in ONLY:
    op, pad = [], []
    # ---------------- PE Section Headers: outer grouped 10-fold on all files, inner grouped 80/20 validation
    if "PE Section Headers" in DATA:
        name = "PE Section Headers"; d = DATA[name].reset_index(drop=True); y = d.malware.values; g = d.vec_id.values
        outer = grouped_splits(y, g, 10, SEED)
        for fn, mono in CFGS + [("E", "adv-grow"), ("E+S", "adv-grow"), ("E", "adv-both"), ("E+S", "adv-both")]:
            cols = FEATS[fn]; X = d[cols].values
            is_adv = isinstance(mono, str)
            p = np.zeros(len(y)); taus = np.zeros((10, len(TARGETS))); models = []; val_fpr = []
            for f, (tr, te) in enumerate(outer):
                inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + f)
                itr, iva = next(inner.split(X[tr], y[tr], g[tr])); itr, iva = tr[itr], tr[iva]
                Xtr, ytr = X[itr], y[itr]
                if is_adv:
                    rng = np.random.default_rng(SEED + f)
                    aug = adv_augment(d.iloc[itr[ytr == 1]], rng, ("grow",) if mono == "adv-grow" else ("grow", "fixed"))
                    Xtr = np.vstack([Xtr, aug[cols].values]); ytr = np.concatenate([ytr, np.ones(len(aug), int)])
                m = make("XGB", SEED, 0 if is_adv else mono).fit(Xtr, ytr); models.append(m)
                pv = score(m, X[iva]); bv = pv[y[iva] == 0]
                taus[f] = [np.quantile(bv, 1 - t) for t in TARGETS]
                val_fpr.append([(bv > tau).mean() for tau in taus[f]])
                p[te] = score(m, X[te])
            fold_of = np.zeros(len(y), int)
            for f, (tr, te) in enumerate(outer): fold_of[te] = f
            label = cfgname(fn, mono) if not is_adv else f"{fn} +{mono}"
            # pooled operating points with per-fold frozen thresholds
            for j, t in enumerate(TARGETS):
                det = p > taus[fold_of, j]
                nb, nm = int((y == 0).sum()), int((y == 1).sum()); fp, tp = int((det & (y == 0)).sum()), int((det & (y == 1)).sum())
                # per distinct vector (one record per vector and label)
                k = pd.DataFrame({"v": g, "y": y, "det": det}).drop_duplicates(["v", "y"])
                op.append({"data": name, "test set": "all files (10 grouped folds, pooled)", "features": label, "target FPR": t,
                           "benign": nb, "malicious": nm, "FP": fp, "TP": tp, "achieved FPR": fp / nb, "achieved TPR": tp / nm,
                           "achieved FPR per distinct vector": float(k[k.y == 0].det.mean()),
                           "achieved TPR per distinct vector": float(k[k.y == 1].det.mean()),
                           "validation FPR (mean over folds)": float(np.mean([v[j] for v in val_fpr])),
                           "ROC AUC": roc_auc_score(y, p), "ROC TPR at target (descriptive)": tpr_at(y, p, t)})
            log("V3 PE", label)
            if "V4" in ONLY and (mono == 0 or mono == 3 or is_adv) and fn != "S":
                for j, t in enumerate(TARGETS):
                    det = (p > taus[fold_of, j]) & (y == 1)
                    if is_adv and t != 0.01: continue
                    ev_all = {}
                    for f in range(10):
                        idx = np.where(det & (fold_of == f))[0]
                        if not len(idx): continue
                        sub = d.iloc[idx]; first = ~sub.duplicated(KEY).values    # identical vectors evade identically
                        res = attack(models[f], cols, sub[first].reset_index(drop=True), taus[f, j])
                        inv = pd.Series(range(first.sum()), index=pd.MultiIndex.from_frame(sub[first][KEY])).reindex(
                            pd.MultiIndex.from_frame(sub[KEY])).values
                        for s_, ev in res.items(): ev_all.setdefault(s_, []).append(ev[inv])
                    ndet = int(det.sum())
                    for s_, evs in ev_all.items():
                        ev = np.concatenate(evs); n_ev = int(ev.sum())
                        pad.append({"data": name, "features": label, "target FPR": t, "scenario": s_, "detected": ndet,
                                    "evaded": n_ev, "evasion": n_ev / max(ndet, 1),
                                    "TPR clean": ndet / (y == 1).sum(), "TPR after": (ndet - n_ev) / (y == 1).sum()})
                    log("V4 PE", label, t)
    # ---------------- EMBER: validation from the training split, frozen threshold on the test split
    if "EMBER 2018" in DATA:
        name = "EMBER 2018"; d = DATA[name]
        tr = d[d.subset == "train"].reset_index(drop=True); te = d[d.subset == "test"].reset_index(drop=True)
        if A.val == "temporal":
            months = sorted(tr.appeared.unique()); vmonths = months[-2:]
            va_mask = tr.appeared.isin(vmonths).values
            log("EMBER validation months:", vmonths, "train months:", months[:-2][:3], "...", months[-3:-2])
        elif A.val == "random-ungrouped":   # stratified random 20%, identical vectors may fall on both sides
            from sklearn.model_selection import train_test_split
            iva = train_test_split(np.arange(len(tr)), test_size=0.2, stratify=tr.malware, random_state=SEED)[1]
            va_mask = np.zeros(len(tr), bool); va_mask[iva] = True
        else:
            rng = np.random.default_rng(SEED)
            itr, iva = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(tr, tr.malware, tr.vec_id))
            va_mask = np.zeros(len(tr), bool); va_mask[iva] = True
        fit, val = tr[~va_mask].reset_index(drop=True), tr[va_mask].reset_index(drop=True)
        seen_fit, seen_all = set(fit.vec_id), set(tr.vec_id)
        yt = te.malware.values
        subsets = [("all test files", np.ones(len(te), bool)),
                   ("first section seen in model training data", te.vec_id.isin(seen_fit).values),
                   ("first section unseen in model training data", ~te.vec_id.isin(seen_fit).values),
                   ("first section unseen in whole training split", ~te.vec_id.isin(seen_all).values)]
        op.append({"data": name, "test set": "INFO", "features": f"validation={A.val}; fit files={len(fit)}; validation files={len(val)} "
                   f"(benign {int((val.malware == 0).sum())}); validation months={sorted(val.appeared.unique()) if A.val == 'temporal' else A.val + ' 20%'}"})
        for fn, mono in CFGS + [("E", "adv-grow"), ("E+S", "adv-grow")]:
            cols = FEATS[fn]; is_adv = isinstance(mono, str)
            Xf, yf = fit[cols].values, fit.malware.values
            if is_adv:
                aug = adv_augment(fit[fit.malware == 1], np.random.default_rng(SEED), ("grow",))
                Xf = np.vstack([Xf, aug[cols].values]); yf = np.concatenate([yf, np.ones(len(aug), int)])
            m = make("XGB", SEED, 0 if is_adv else mono).fit(Xf, yf)
            bv = score(m, val[cols].values)[val.malware.values == 0]
            taus = {t: np.quantile(bv, 1 - t) for t in TARGETS}
            vfpr = {t: float((bv > tau).mean()) for t, tau in taus.items()}
            p = score(m, te[cols].values)
            label = cfgname(fn, mono) if not is_adv else f"{fn} +{mono}"
            for sname, msk in subsets:
                op += op_rows(name, sname, label, yt[msk], p[msk], taus)
            for r in op[-len(subsets) * len(TARGETS):]: r["validation FPR"] = vfpr[r["target FPR"]]
            log("V3 EMBER", label)
            if "V4" in ONLY and fn != "S":
                for t in TARGETS:
                    if is_adv and t != 0.01: continue
                    det = np.where((p > taus[t]) & (yt == 1))[0]
                    sub = te.iloc[det]; first = ~sub.duplicated(KEY).values
                    res = attack(m, cols, sub[first].reset_index(drop=True), taus[t]) if len(det) else {}
                    inv = pd.Series(range(first.sum()), index=pd.MultiIndex.from_frame(sub[first][KEY])).reindex(
                        pd.MultiIndex.from_frame(sub[KEY])).values if len(det) else None
                    unseen = (~te.vec_id.isin(seen_fit).values)[det]
                    for s_, ev in res.items():
                        ev = ev[inv]
                        pad.append({"data": name, "features": label, "target FPR": t, "scenario": s_, "detected": len(det),
                                    "evaded": int(ev.sum()), "evasion": ev.mean(), "TPR clean": len(det) / (yt == 1).sum(),
                                    "TPR after": (len(det) - ev.sum()) / (yt == 1).sum(),
                                    "detected unseen": int(unseen.sum()), "evasion among unseen": float(ev[unseen].mean()) if unseen.any() else np.nan})
                    log("V4 EMBER", label, t)
    if op: save(pd.DataFrame(op), "v3_frozen_thresholds.csv")
    if pad: save(pd.DataFrame(pad), "v4_padding_frozen.csv")
log("done")
