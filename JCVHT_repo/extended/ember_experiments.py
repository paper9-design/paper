"""External validation on EMBER 2018 (first-section header features).

Input: CSV produced by extract_ember_sections.py (799,920 labelled samples).
    python extended/ember_experiments.py ember_first_sections.csv
Outputs go to results_ember/.

R1 descriptives and duplicate audit      R5 size-matched design
R2 leakage: random vs grouped CV         R6 padding attack (temporal split)
R3 official temporal split               R7 monotone (padding-certified) model
R4 family-grouped CV (AVClass)           R8 first-section name: packed vs unpacked subgroups
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier
from exact_certificate import entropy_bounds, certified_evasion

warnings.filterwarnings("ignore")
SEED, FOLDS = 42, 5
IN = sys.argv[1] if len(sys.argv) > 1 else "ember_first_sections.csv"
OUT = "results_ember"; os.makedirs(OUT, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)

d = pd.read_csv(IN, keep_default_na=False, na_values=[""])
d = d.rename(columns={"first_entropy": "entropy", "first_size": "size_of_data", "first_vsize": "virtual_size",
                      "label": "malware"})
d["first_name"] = d.first_name.fillna("").astype(str)
d["avclass"] = d.avclass.fillna("").astype(str)
def add_features(x):
    x["log_raw"] = np.log1p(x.size_of_data); x["log_vsize"] = np.log1p(x.virtual_size)
    x["log_ratio"] = x.log_vsize - x.log_raw
    x["log_B"] = np.log1p(x.size_of_data * x.entropy / 8.0)
    return x
add_features(d)
KEY = ["entropy", "size_of_data", "virtual_size"]
d["tuple_id"] = d.groupby(KEY).ngroup()
d["near_id"] = d.groupby([d.size_of_data, d.virtual_size, d.entropy.round(2)]).ngroup()
FEATS = {"E": ["entropy"], "S": ["log_raw", "log_vsize", "log_ratio"],
         "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"], "B+raw+vsize": ["log_B", "log_raw", "log_vsize"]}
log("loaded", d.shape, d.groupby(["subset", "malware"]).size().to_dict())

def xgb(seed, mono=0):
    kw = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss",
              n_jobs=2, random_state=seed, tree_method="hist")
    if mono: kw["monotone_constraints"] = "(" + ",".join(["1"] * mono) + ")"
    return XGBClassifier(**kw)
def tpr_at(y, p, f):
    fpr, tpr, _ = roc_curve(y, p); return tpr[fpr <= f].max()
def metr(y, p):
    return {"AUC": roc_auc_score(y, p), "TPR@0.1%FPR": tpr_at(y, p, 0.001),
            "TPR@1%FPR": tpr_at(y, p, 0.01), "TPR@5%FPR": tpr_at(y, p, 0.05)}
def oof(X, y, seed, groups=None, mono=0):
    p = np.zeros(len(y))
    cv = (StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(X, y, groups) if groups is not None
          else StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(X, y))
    for tr, te in cv:
        m = xgb(seed, mono).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return p

# ------------------------------------------------------------------ R1 descriptives and duplicate audit
lab = d.malware.map({0: "benign", 1: "malicious"})
desc = d.groupby(lab).entropy.describe(percentiles=[.25, .5, .75]); desc.to_csv(f"{OUT}/r1_entropy_descriptive.csv")
bands = pd.crosstab(pd.cut(d.entropy, [0, 6, 6.5, 7, 7.2, 8.01], right=False, include_lowest=True), lab,
                    normalize="columns").mul(100).round(1); bands.to_csv(f"{OUT}/r1_entropy_bands_pct.csv")
med = d.groupby(lab)[["size_of_data", "virtual_size"]].median(); med.to_csv(f"{OUT}/r1_size_median.csv")
grp = d.groupby("tuple_id").agg(n=("sha256", "size"), mal=("malware", "sum"))
mixed = grp[(grp.mal > 0) & (grp.mal < grp.n)]
audit = []
for v, name in [(1, "malicious"), (0, "benign")]:
    x = d[d.malware == v]
    audit.append({"class": name, "files": len(x), "distinct first sections": x.tuple_id.nunique(),
                  "share distinct": x.tuple_id.nunique() / len(x),
                  "files in largest group": int(x.tuple_id.value_counts().iloc[0]),
                  "empty raw first section": int((x.size_of_data == 0).sum())})
audit = pd.DataFrame(audit)
audit_extra = pd.Series({"mixed tuples": len(mixed), "files in mixed tuples": int(mixed.n.sum())})
audit.to_csv(f"{OUT}/r1_duplicate_audit.csv", index=False); audit_extra.to_csv(f"{OUT}/r1_duplicate_mixed.csv")
empty_names = (d[d.size_of_data == 0].groupby([lab, "first_name"]).size().rename("files")
               .reset_index().sort_values("files", ascending=False).head(20))
empty_names.to_csv(f"{OUT}/r1_empty_raw_names.csv", index=False)
log("R1\n", desc.round(3), "\n", bands, "\n", med, "\n", audit.to_string(), "\n", audit_extra.to_dict(), "\n", empty_names.head(10))

# ------------------------------------------------------------------ R2 leakage on the training split (file level)
tr = d[d.subset == "train"].reset_index(drop=True); y_tr = tr.malware.values
rows = []
for fn in ["E", "E+S"]:
    X = tr[FEATS[fn]].values
    for gname, g in [("random CV", None), ("exact duplicates grouped", tr.tuple_id.values),
                     ("near duplicates grouped", tr.near_id.values)]:
        rows.append({"features": fn, "scheme": gname, **metr(y_tr, oof(X, y_tr, SEED, g))}); log("R2", fn, gname)
r2 = pd.DataFrame(rows); r2.to_csv(f"{OUT}/r2_leakage.csv", index=False); log("R2\n", r2.round(3).to_string())

# ------------------------------------------------------------------ R3 temporal split (train: up to 2018-10, test: 2018-11/12)
te = d[d.subset == "test"].reset_index(drop=True); y_te = te.malware.values
seen = set(tr.tuple_id)
te_novel = te[~te.tuple_id.isin(seen)].reset_index(drop=True)
rows = []; MODELS = {}
for fn in ["E", "S", "E+S", "B+raw+vsize"]:
    for mono in ([0, 3] if fn == "B+raw+vsize" else [0]):
        m = xgb(SEED, mono).fit(tr[FEATS[fn]].values, y_tr); MODELS[(fn, mono)] = m
        name = fn + (" (monotone)" if mono else "")
        for sname, s in [("all test samples", te), ("test samples with first section unseen in training", te_novel)]:
            rows.append({"features": name, "test set": sname, "n": len(s), "malicious": int(s.malware.sum()),
                         **metr(s.malware.values, m.predict_proba(s[FEATS[fn]].values)[:, 1])})
        log("R3", name)
r3 = pd.DataFrame(rows); r3.to_csv(f"{OUT}/r3_temporal.csv", index=False); log("R3\n", r3.round(3).to_string())

# ------------------------------------------------------------------ R4 family-grouped CV (training split)
fam = np.where((tr.malware == 1) & (tr.avclass != ""), "fam:" + tr.avclass, "tuple:" + tr.tuple_id.astype(str))
fam_id = pd.Series(fam).astype("category").cat.codes.values
rows = []
for fn in ["E", "E+S"]:
    rows.append({"features": fn, "scheme": "families grouped (and identical sections)",
                 **metr(y_tr, oof(tr[FEATS[fn]].values, y_tr, SEED, fam_id))}); log("R4", fn)
r4 = pd.DataFrame(rows)
r4_info = pd.Series({"malicious with AVClass label": int(((tr.malware == 1) & (tr.avclass != "")).sum()),
                     "families": tr.loc[tr.malware == 1, "avclass"].replace("", np.nan).nunique(),
                     "largest family share": tr.loc[tr.malware == 1, "avclass"].replace("", np.nan).value_counts(normalize=True).iloc[0]})
r4.to_csv(f"{OUT}/r4_family_grouped.csv", index=False); r4_info.to_csv(f"{OUT}/r4_family_info.csv")
log("R4\n", r4.round(3).to_string(), "\n", r4_info.to_dict())

# ------------------------------------------------------------------ R5 size-matched design (training split, distinct sections)
sec = tr[~tr.tuple_id.isin(mixed.index)].drop_duplicates("tuple_id").reset_index(drop=True)
pos = sec[sec.size_of_data > 0].copy(); pos["bin"] = np.floor(np.log2(pos.size_of_data) / 0.05)
def matched(r):
    parts = []
    for _, g in pos.groupby("bin"):
        b, m = g[g.malware == 0], g[g.malware == 1]; k = min(len(b), len(m))
        if k: parts += [b.sample(k, random_state=r), m.sample(k, random_state=r)]
    return pd.concat(parts).reset_index(drop=True)
def reference(r):
    b = matched(r); b = b[b.malware == 0]
    return pd.concat([b, pos[pos.malware == 1].sample(len(b), random_state=r)]).reset_index(drop=True)
rows = []
for dn, sampler in [("size-matched", matched), ("reference", reference)]:
    for r in range(3):
        s = sampler(r); y = s.malware.values
        for fn in ["E", "S", "E+S"]:
            rows.append({"design": dn, "repeat": r, "features": fn, "n": len(s), **metr(y, oof(s[FEATS[fn]].values, y, r))})
    log("R5", dn)
r5 = pd.DataFrame(rows); r5.to_csv(f"{OUT}/r5_size_matched_all_runs.csv", index=False)
r5m = r5.groupby(["design", "features"])[["n", "AUC", "TPR@1%FPR", "TPR@5%FPR"]].agg(["mean", "std"])
r5m.to_csv(f"{OUT}/r5_size_matched_summary.csv"); log("R5 sections:", len(sec), "\n", r5m.round(3))

# ------------------------------------------------------------------ R6 + R7 padding attack on the temporal test set
RATIOS = [0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8]
def hb(l):
    l = np.clip(l, 1e-12, 1 - 1e-12); return -(l * np.log2(l) + (1 - l) * np.log2(1 - l))
def padded_at(x, r, He, mode):
    raw = x.size_of_data.values
    out = pd.DataFrame({"entropy": He, "size_of_data": raw * (1 + r),
                        "virtual_size": x.virtual_size.values + (raw * r if mode == "grow" else 0)})
    return add_features(out)
def padded(x, r, a, mode):
    lo, up = entropy_bounds(x.entropy.values, x.size_of_data.values, r)
    return padded_at(x, r, lo + a * (up - lo), mode)
rows = []
for (fn, mono), m in MODELS.items():
    cols = FEATS[fn]; p = m.predict_proba(te[cols].values)[:, 1]
    for fpr_t in [0.01, 0.05]:
        tau = np.quantile(p[y_te == 0], 1 - fpr_t); det = (p > tau) & (y_te == 1); idx = np.where(det)[0]
        for mode in ["grow", "fixed"]:
            res = {"features": fn + (" (monotone)" if mono else ""), "FPR": fpr_t, "vsize": mode,
                   "TPR clean": det.sum() / (y_te == 1).sum()}
            feat = lambda rows, r, He, mode=mode: padded_at(rows, r, He, mode)
            for scen, grid in [("guaranteed", None), ("byte absent", [1.0])]:
                ev = np.zeros(len(idx), bool)
                for r in RATIOS:
                    if not len(idx): break
                    if grid is None:   # exact check over the whole entropy interval (exact_certificate.py)
                        ok = certified_evasion(m, cols, te.iloc[idx], r, tau, feat)
                    else:
                        ok = np.ones(len(idx), bool)
                        for a in grid:
                            ok &= m.predict_proba(padded(te.iloc[idx], r, a, mode)[cols].values)[:, 1] <= tau
                    ev |= ok
                res[f"evasion {scen}"] = ev.mean() if len(idx) else 0.0
                res[f"TPR after attack ({scen})"] = (len(idx) - ev.sum()) / (y_te == 1).sum()
            rows.append(res)
    log("R6", fn, mono)
r6 = pd.DataFrame(rows); r6.to_csv(f"{OUT}/r6_padding_temporal.csv", index=False); log("R6\n", r6.round(3).to_string())

# ------------------------------------------------------------------ R8 packed vs unpacked subgroups (first-section name)
PACKED = {"UPX0", "UPX1", ".MPRESS1", ".MPRESS2", "packerBY", ".aspack", ".adata", ".petite", "nsp0", ".nsp0"}
def group(x):
    if x.size_of_data == 0: return "empty raw"
    if x.first_name in PACKED: return "packer-named"
    if x.first_name in (".text", "CODE", ".code"): return "code-named (.text/CODE/.code)"
    return "other"
d["name_group"] = [group(x) for x in d[["size_of_data", "first_name"]].itertuples(index=False)]
rows = []
for gname, g in d.groupby("name_group"):
    y = g.malware.values
    rows.append({"group": gname, "files": len(g), "malicious share": y.mean(),
                 "rank AUC of entropy": roc_auc_score(y, g.entropy) if 0 < y.mean() < 1 else np.nan,
                 "median entropy benign": g.loc[y == 0, "entropy"].median(),
                 "median entropy malicious": g.loc[y == 1, "entropy"].median()})
rows.append({"group": "all", "files": len(d), "malicious share": d.malware.mean(),
             "rank AUC of entropy": roc_auc_score(d.malware, d.entropy),
             "median entropy benign": d.loc[d.malware == 0, "entropy"].median(),
             "median entropy malicious": d.loc[d.malware == 1, "entropy"].median()})
r8 = pd.DataFrame(rows); r8.to_csv(f"{OUT}/r8_name_groups.csv", index=False); log("R8\n", r8.round(3).to_string())
log("done")
