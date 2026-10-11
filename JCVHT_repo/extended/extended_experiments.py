"""Extended experiments on the PE Section Headers data.

X1  Information content B = n*H/8 and a padding-certified monotone model
X2  Adversarial training against padding (empirical defence)
X3  Near-duplicate grouping: sensitivity of the leakage result
X4  Virtual address of the first section as an extra structural trace

Run from the folder that contains pe_section_headers.csv:
    python extended/extended_experiments.py
Outputs go to results_ext/.
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
from xgboost import XGBClassifier
from exact_certificate import entropy_bounds, certified_evasion

warnings.filterwarnings("ignore")
SEED, REPEATS, FOLDS = 42, 10, 10
DATA = sys.argv[1] if len(sys.argv) > 1 else "pe_section_headers.csv"
OUT = "results_ext"; os.makedirs(OUT, exist_ok=True)
KEY = ["entropy", "size_of_data", "virtual_size"]
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

# ---------------------------------------------------------------- cleaning (identical to entropy_malware_analysis.ipynb)
raw = pd.read_csv(DATA)
df = raw.drop_duplicates()
conflict = df.groupby("hash").malware.nunique(); conflict = conflict[conflict > 1].index
df = df[~df.hash.isin(conflict)]
df = df.sort_values(["hash", "virtual_address"]).drop_duplicates("hash", keep="first").reset_index(drop=True)
df["tuple_id"] = df.groupby(KEY).ngroup()
grp = df.groupby("tuple_id").agg(n=("hash", "size"), mal=("malware", "sum"))
mixed_ids = grp[(grp.mal > 0) & (grp.mal < grp.n)].index
sec = df[~df.tuple_id.isin(mixed_ids)].drop_duplicates("tuple_id").reset_index(drop=True)

def add_features(d):
    d["log_raw"] = np.log1p(d.size_of_data)
    d["log_vsize"] = np.log1p(d.virtual_size)
    d["log_ratio"] = d.log_vsize - d.log_raw
    d["log_B"] = np.log1p(d.size_of_data * d.entropy / 8.0)      # order-0 information content in bytes
    d["va_gt_page"] = (d.virtual_address > 4096).astype(int)
    return d
for d in (df, sec): add_features(d)
assert (len(df), int(df.malware.sum()), len(sec), int(sec.malware.sum())) == (43139, 41444, 17605, 16274), "cleaning differs"
y_sec = sec.malware.values
log("data:", len(df), "files,", len(sec), "sections")

# ---------------------------------------------------------------- helpers
FEATS = {"E": ["entropy"], "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"],
         "B": ["log_B"], "B+raw+vsize": ["log_B", "log_raw", "log_vsize"],
         "E+S+VA": ["entropy", "log_raw", "log_vsize", "log_ratio", "va_gt_page"]}

def xgb(seed, monotone=None):
    kw = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
              eval_metric="logloss", n_jobs=2, random_state=seed)
    if monotone is not None: kw["monotone_constraints"] = "(" + ",".join(["1"] * monotone) + ")"
    return XGBClassifier(**kw)

CONFIGS = {  # name -> (feature set, monotone?)
    "XGB E": ("E", False), "XGB E+S": ("E+S", False),
    "XGB B": ("B", False), "XGB B+raw+vsize": ("B+raw+vsize", False),
    "Mono B": ("B", True), "Mono B+raw+vsize": ("B+raw+vsize", True)}

def make(cfg, seed):
    f, mono = CONFIGS[cfg]; return xgb(seed, len(FEATS[f]) if mono else None)

def tpr_at(y, p, f):
    fpr, tpr, _ = roc_curve(y, p); return tpr[fpr <= f].max()

def metr(y, p):
    return {"AUC": roc_auc_score(y, p), "Acc": accuracy_score(y, p >= 0.5),
            "TPR@1%FPR": tpr_at(y, p, 0.01), "TPR@5%FPR": tpr_at(y, p, 0.05)}

def oof(X, y, factory, seed, groups=None):
    p = np.zeros(len(y))
    cv = (StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(X, y, groups) if groups is not None
          else StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y))
    for tr, te in cv:
        m = factory(seed); m.fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return p

# ---------------------------------------------------------------- padding model (as in entropy_malware_analysis.ipynb)
RATIOS = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]
def hb(l):
    l = np.clip(l, 1e-12, 1 - 1e-12); return -(l * np.log2(l) + (1 - l) * np.log2(1 - l))

def padded_at(d, r, He, vsize_mode="grow"):
    """Append r*n bytes and give the padded section entropy He."""
    raw = d.size_of_data.values
    newraw = raw * (1 + r)
    vs = d.virtual_size.values + raw * r if vsize_mode == "grow" else d.virtual_size.values
    out = pd.DataFrame({"entropy": He, "size_of_data": newraw, "virtual_size": vs,
                        "virtual_address": d.virtual_address.values})
    return add_features(out)

def padded(d, r, a, vsize_mode="grow"):
    """Entropy placed at fraction a between the bounds lam*H and lam*H+h(lam) of Proposition 1."""
    lo, up = entropy_bounds(d.entropy.values, d.size_of_data.values, r)
    return padded_at(d, r, lo + a * (up - lo), vsize_mode)

def padding_attack(cfg, fpr_t=0.01, vsize_mode="grow", adv=False, adv_modes=("grow",)):
    """Fit 10 fold models on the section-level data; return clean and post-attack detection numbers."""
    cols = FEATS[CONFIGS[cfg][0]]; X = sec[cols].values
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y_sec))
    p = np.zeros(len(y_sec)); models = []
    rng = np.random.default_rng(SEED)
    for tr, te in folds:
        Xtr, ytr = X[tr], y_sec[tr]
        if adv:   # one padded copy of every malicious training section, random ratio and position
            mal = sec.iloc[tr[ytr == 1]]
            r = rng.choice(RATIOS, len(mal)); a = rng.uniform(0, 1, len(mal))
            grow = rng.choice([m == "grow" for m in adv_modes], len(mal))
            parts = []
            for rv in RATIOS:
                sel = r == rv
                if sel.any():
                    lam = 1 / (1 + rv); H = mal.entropy.values[sel]; rawv = mal.size_of_data.values[sel]
                    lo, up = lam * H, np.minimum(lam * H + hb(lam), 8.0)
                    He = np.where(rawv == 0, H, lo + a[sel] * (up - lo))
                    parts.append(add_features(pd.DataFrame({
                        "entropy": He, "size_of_data": rawv * (1 + rv),
                        "virtual_size": mal.virtual_size.values[sel] + np.where(grow[sel], rawv * rv, 0),
                        "virtual_address": mal.virtual_address.values[sel]})))
            aug = pd.concat(parts)
            Xtr = np.vstack([Xtr, aug[cols].values]); ytr = np.concatenate([ytr, np.ones(len(aug), int)])
        m = make(cfg, SEED).fit(Xtr, ytr); p[te] = m.predict_proba(X[te])[:, 1]; models.append(m)
    tau = np.quantile(p[y_sec == 0], 1 - fpr_t)
    det = (p > tau) & (y_sec == 1)
    res = {"config": cfg + (" +adv(" + "/".join(adv_modes) + ")" if adv else ""), "vsize": vsize_mode, "FPR": fpr_t,
           "AUC clean": roc_auc_score(y_sec, p), "TPR clean": det.sum() / (y_sec == 1).sum()}
    feat = lambda rows, r, He: padded_at(rows, r, He, vsize_mode)
    for scen, grid in [("guaranteed", None), ("byte absent", [1.0]), ("lower bound", [0.0])]:
        evaded = np.zeros(len(y_sec), bool)
        for r in RATIOS:
            if grid is None:   # exact: every entropy in the interval of Proposition 1 (exact_certificate.py)
                ok = np.zeros(len(y_sec), bool)
                for (tr, te), m in zip(folds, models):
                    idx = te[det[te]]
                    if len(idx): ok[idx] = certified_evasion(m, cols, sec.iloc[idx], r, tau, feat)
            else:
                ok = np.ones(len(y_sec), bool)
                for a in grid:
                    s = np.ones(len(y_sec))
                    for (tr, te), m in zip(folds, models):
                        idx = te[det[te]]
                        if len(idx): s[idx] = m.predict_proba(padded(sec.iloc[idx], r, a, vsize_mode)[cols].values)[:, 1]
                    ok &= s <= tau
            evaded |= ok & det
        res[f"evasion {scen}"] = evaded.sum() / max(det.sum(), 1)
        res[f"TPR after attack ({scen})"] = (det & ~evaded).sum() / (y_sec == 1).sum()
    return res

# ---------------------------------------------------------------- X1a  certificate check on synthetic byte counts
def H(c):
    q = c[c > 0] / c.sum(); return -(q * np.log2(q)).sum()
rng = np.random.default_rng(0); worst = np.inf
for t in range(20000):
    n = rng.integers(1, 5000); k = rng.integers(0, 20000)
    x = rng.multinomial(n, rng.dirichlet(np.full(256, 10 ** rng.uniform(-3, 1))))
    yv = (np.bincount([rng.integers(256)], minlength=256) * k if t % 2 == 0
          else rng.multinomial(k, rng.dirichlet(np.full(256, 10 ** rng.uniform(-3, 1)))))
    worst = min(worst, (n + k) * H(x + yv) - n * H(x))
pd.Series({"trials": 20000, "min (n+k)H(q) - nH(p)": worst}).to_csv(f"{OUT}/x1_certificate_check.csv")
log("X1a: min increase of n*H under random appends =", worst)

# ---------------------------------------------------------------- X1b  clean performance, full data (section level)
rows = []
for cfg in CONFIGS:
    p = oof(sec[FEATS[CONFIGS[cfg][0]]].values, y_sec, lambda s, c=cfg: make(c, s), SEED)
    rows.append({"config": cfg, **metr(y_sec, p)})
x1_full = pd.DataFrame(rows); x1_full.to_csv(f"{OUT}/x1_full_data.csv", index=False); log("X1b\n", x1_full.round(3))

# ---------------------------------------------------------------- X1c  balanced and size-matched designs
ben, malp = sec[sec.malware == 0], sec[sec.malware == 1]
W = 0.05
pos = sec[sec.size_of_data > 0].copy(); pos["bin"] = np.floor(np.log2(pos.size_of_data) / W)
def matched(r):
    parts = []
    for _, g in pos.groupby("bin"):
        b, m = g[g.malware == 0], g[g.malware == 1]; k = min(len(b), len(m))
        if k: parts += [b.sample(k, random_state=r), m.sample(k, random_state=r)]
    return pd.concat(parts).reset_index(drop=True)
designs = {"balanced": lambda r: pd.concat([ben, malp.sample(len(ben), random_state=r)]).reset_index(drop=True),
           "size-matched": matched}
rows = []
for dn, sampler in designs.items():
    for r in range(REPEATS):
        d = sampler(r); y = d.malware.values
        for cfg in CONFIGS:
            rows.append({"design": dn, "config": cfg, "repeat": r,
                         **metr(y, oof(d[FEATS[CONFIGS[cfg][0]]].values, y, lambda s, c=cfg: make(c, s), r))})
    log("X1c design done:", dn)
x1_des = pd.DataFrame(rows); x1_des.to_csv(f"{OUT}/x1_designs_all_runs.csv", index=False)
x1_des_mean = x1_des.groupby(["design", "config"])[["AUC", "Acc", "TPR@1%FPR", "TPR@5%FPR"]].agg(["mean", "std"])
x1_des_mean.to_csv(f"{OUT}/x1_designs_summary.csv"); log("X1c\n", x1_des_mean.round(3))

# ---------------------------------------------------------------- X1d + X2  padding attacks
rows = []
for cfg in ["XGB E", "XGB E+S", "XGB B+raw+vsize", "Mono B", "Mono B+raw+vsize"]:
    for fpr_t in [0.01, 0.05]:
        for vm in ["grow", "fixed"]:
            rows.append(padding_attack(cfg, fpr_t, vm)); log("attack", cfg, fpr_t, vm)
for cfg in ["XGB E", "XGB E+S"]:
    for modes in [("grow",), ("grow", "fixed")]:
        for fpr_t in [0.01, 0.05]:
            for vm in ["grow", "fixed"]:
                rows.append(padding_attack(cfg, fpr_t, vm, adv=True, adv_modes=modes)); log("adv-trained", cfg, modes, fpr_t, vm)
att = pd.DataFrame(rows); att.to_csv(f"{OUT}/x1x2_padding_attacks.csv", index=False)
log("X1d/X2\n", att.round(3).to_string())

# ---------------------------------------------------------------- X3  near-duplicate grouping (file level)
y_file = df.malware.values
GROUPINGS = {"random CV (no groups)": None,
             "exact duplicates grouped": df.tuple_id.values,
             "near duplicates: same raw size, vsize, entropy to 2 decimals":
                 df.groupby([df.size_of_data, df.virtual_size, df.entropy.round(2)]).ngroup().values,
             "same raw size": df.groupby("size_of_data").ngroup().values}
rows = []
for fn in ["E", "E+S"]:
    for gname, g in GROUPINGS.items():
        p = oof(df[FEATS[fn]].values, y_file, lambda s: xgb(s), SEED, groups=g)
        rows.append({"features": fn, "grouping": gname, "groups": len(np.unique(g)) if g is not None else len(df),
                     **metr(y_file, p)})
        log("X3", fn, gname)
# section level: residual near-duplicates after exact deduplication
SEC_GROUPS = {"random CV": None,
              "near duplicates grouped": sec.groupby([sec.size_of_data, sec.virtual_size, sec.entropy.round(2)]).ngroup().values,
              "same raw size grouped": sec.groupby("size_of_data").ngroup().values}
for fn in ["E", "E+S"]:
    for gname, g in SEC_GROUPS.items():
        p = oof(sec[FEATS[fn]].values, y_sec, lambda s: xgb(s), SEED, groups=g)
        rows.append({"level": "section", "features": fn, "grouping": gname,
                     "groups": len(np.unique(g)) if g is not None else len(sec), **metr(y_sec, p)})
        log("X3b", fn, gname)
x3 = pd.DataFrame(rows); x3["level"] = x3["level"].fillna("file"); x3.to_csv(f"{OUT}/x3_near_duplicates.csv", index=False); log("X3\n", x3.round(3).to_string())

# ---------------------------------------------------------------- X4  virtual address of the first section
x4_counts = pd.crosstab(sec.va_gt_page.map({0: "VA = 0x1000", 1: "VA > 0x1000"}),
                        sec.malware.map({0: "benign", 1: "malicious"}))
x4_counts.to_csv(f"{OUT}/x4_va_counts.csv")
rows = []
for dn, sampler in designs.items():
    for r in range(REPEATS):
        d = sampler(r); y = d.malware.values
        for fn in ["E+S", "E+S+VA"]:
            rows.append({"design": dn, "features": fn, "repeat": r,
                         **metr(y, oof(d[FEATS[fn]].values, y, lambda s: xgb(s), r))})
x4 = pd.DataFrame(rows); x4.to_csv(f"{OUT}/x4_va_all_runs.csv", index=False)
x4_mean = x4.groupby(["design", "features"])[["AUC", "TPR@1%FPR", "TPR@5%FPR"]].agg(["mean", "std"])
x4_mean.to_csv(f"{OUT}/x4_va_summary.csv"); log("X4\n", x4_counts, "\n", x4_mean.round(3))
log("done")
