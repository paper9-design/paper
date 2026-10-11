"""Fig. 3 of the manuscript: ROC curves of XGBoost on distinct first sections (PE Section Headers, EMBER).
Needs results_ember/r9_oof_scores.npz (from ember_classifiers.py).
    python extended/make_roc_figure.py pe_section_headers.csv   -> Fig3.pdf
"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, roc_auc_score
from xgboost import XGBClassifier
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
 "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "axes.edgecolor": "#888", "savefig.bbox": "tight", "pdf.fonttype": 42})
KEY = ["entropy", "size_of_data", "virtual_size"]
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "pe_section_headers.csv").drop_duplicates()
c = df.groupby("hash").malware.nunique(); df = df[~df.hash.isin(c[c > 1].index)]
df = df.sort_values(["hash", "virtual_address"]).drop_duplicates("hash").reset_index(drop=True); df["t"] = df.groupby(KEY).ngroup()
g = df.groupby("t").malware.agg(["size", "sum"]); mixed = g[(g["sum"] > 0) & (g["sum"] < g["size"])].index
sec = df[~df.t.isin(mixed)].drop_duplicates("t").reset_index(drop=True)
sec["log_raw"] = np.log1p(sec.size_of_data); sec["log_vsize"] = np.log1p(sec.virtual_size); sec["log_ratio"] = sec.log_vsize - sec.log_raw
F = {"E": ["entropy"], "S": ["log_raw", "log_vsize", "log_ratio"], "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"]}
y = sec.malware.values; pe = {}
for fn, cols in F.items():
    X = sec[cols].values; p = np.zeros(len(y))
    for a, b in StratifiedKFold(10, shuffle=True, random_state=42).split(X, y):
        p[b] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss",
                             n_jobs=2, random_state=42).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    pe[fn] = p
z = np.load("results_ember/r9_oof_scores.npz"); ye = z["y"]; em = {fn: z[f"XGBoost_{fn}"] for fn in F}
sty = {"E": ("#2a78d6", "-"), "S": ("#1baf7a", "--"), "E+S": ("#eb6834", "-")}
fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.2))
for r, (name, yy, P) in enumerate([("PE Section Headers", y, pe), ("EMBER 2018 (training split)", ye, em)]):
    for ci, xl in enumerate([(0, 1), (0, 0.10)]):
        ax = axes[r, ci]
        for fn in F:
            fpr, tpr, _ = roc_curve(yy, P[fn]); col, ls = sty[fn]
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.6, label=f"{fn} (AUC {roc_auc_score(yy, P[fn]):.3f})")
        ax.set_xlim(*xl); ax.set_ylim(0, 1.01)
        if r == 1: ax.set_xlabel("False positive rate")
        if ci == 0:
            ax.set_ylabel("True positive rate"); ax.plot([0, 1], [0, 1], color="#bbb", lw=0.8, ls=":")
            ax.legend(frameon=False, loc="lower right", fontsize=7.5)
        ax.set_title(f"{name}: " + ("full range" if ci == 0 else "FPR ≤ 10%"), fontsize=8.5)
fig.tight_layout(); fig.savefig("Fig3.pdf")
