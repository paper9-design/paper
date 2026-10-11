"""EMBER distinct sections: RF and XGBoost (E, E+S) with near-duplicate and same-raw-size grouping.
    python extended/ember_classifiers_groups.py ember_first_sections.csv   -> results_ember/r9_grouped.csv
"""
import sys, warnings, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "ember_first_sections.csv", keep_default_na=False, na_values=[""])
d = d.rename(columns={"first_entropy": "entropy", "first_size": "size_of_data", "first_vsize": "virtual_size", "label": "malware"})
tr = d[d.subset == "train"].copy(); KEY = ["entropy", "size_of_data", "virtual_size"]
tr["tuple_id"] = tr.groupby(KEY).ngroup(); g = tr.groupby("tuple_id").malware.agg(["size", "sum"])
sec = tr[~tr.tuple_id.isin(g[(g["sum"] > 0) & (g["sum"] < g["size"])].index)].drop_duplicates("tuple_id").reset_index(drop=True)
sec["log_raw"] = np.log1p(sec.size_of_data); sec["log_vsize"] = np.log1p(sec.virtual_size); sec["log_ratio"] = sec.log_vsize - sec.log_raw
y = sec.malware.values
F = {"E": ["entropy"], "E+S": ["entropy", "log_raw", "log_vsize", "log_ratio"]}
G = {"near duplicates grouped": sec.groupby([sec.size_of_data, sec.virtual_size, sec.entropy.round(2)]).ngroup().values,
     "same raw size grouped": sec.groupby("size_of_data").ngroup().values}
M = {"RF": lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=2, random_state=42),
     "XGBoost": lambda: XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", n_jobs=2, random_state=42, tree_method="hist")}
def tpr(y, p, f):
    a, b, _ = roc_curve(y, p); return b[a <= f].max()
rows = []
for gn, gr in G.items():
    for mn, mk in M.items():
        for fn, cols in F.items():
            X = sec[cols].values; p = np.zeros(len(y))
            for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, gr):
                p[b] = mk().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
            rows.append({"grouping": gn, "groups": len(np.unique(gr)), "model": mn, "features": fn, "AUC": roc_auc_score(y, p), "TPR@1%FPR": tpr(y, p, 0.01), "TPR@5%FPR": tpr(y, p, 0.05)})
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results_ember/r9_grouped.csv", index=False)
