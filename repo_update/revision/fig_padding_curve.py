"""Fig. 5 of the revision: evasion of XGBoost (PE Section Headers) as a function of the padding fraction,
virtual size growing, single repeated byte, thresholds frozen on training-only validation data (as V3/V4).
Usage: python -I fig_padding_curve.py pe_section_headers.csv OUTDIR
Reuses the definitions of revision_experiments.py (same folder)."""
import sys, os
here = os.path.dirname(os.path.abspath(__file__))
pe, out = sys.argv[1], sys.argv[2]
sys.argv = [os.path.join(here, "revision_experiments.py"), pe, "-", out, "--only", "none"]
src = open(os.path.join(here, "revision_experiments.py")).read().split("# ================================================================== V1")[0]
exec(compile(src, "revision_experiments.py", "exec"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

name = "PE Section Headers"; d = DATA[name].reset_index(drop=True); y = d.malware.values; g = d.vec_id.values
outer = grouped_splits(y, g, 10, SEED); rows = []
for fn in ["E", "E+S"]:
    cols = FEATS[fn]; X = d[cols].values
    cert = {r: 0 for r in RATIOS}; absent = {r: 0 for r in RATIOS}; ndet = 0
    for f, (tr, te) in enumerate(outer):
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + f)
        itr, iva = next(inner.split(X[tr], y[tr], g[tr])); itr, iva = tr[itr], tr[iva]
        m = make("XGB", SEED, 0).fit(X[itr], y[itr])
        bv = score(m, X[iva])[y[iva] == 0]; tau = np.quantile(bv, 0.99)
        det = te[(score(m, X[te]) > tau) & (y[te] == 1)]; ndet += len(det)
        if not len(det): continue
        sub = d.iloc[det]; H = sub.entropy.values; n = sub.size_of_data.values.astype(float); v = sub.virtual_size.values.astype(float)
        for r in RATIOS:
            k = n * r; lam = np.where(n > 0, n / (n + k), 1.0)
            lo = lam * H; up = np.minimum(lo + hb(lam), 8.0)
            lo = np.where(n == 0, H, lo); up = np.where(n == 0, H, up)
            cert[r] += int((max_score(m, cols, lo, up, n + k, v + k) <= tau).sum())
            Xa = add_features(pd.DataFrame({"entropy": up, "size_of_data": n + k, "virtual_size": v + k}))[cols].values
            absent[r] += int((score(m, Xa) <= tau).sum())
    for r in RATIOS:
        rows.append({"features": fn, "ratio": r, "detected": ndet, "certified": cert[r] / ndet, "byte absent": absent[r] / ndet})
    log(fn, ndet)
res = pd.DataFrame(rows); res.to_csv(os.path.join(out, "fig_padding_curve.csv"), index=False); print(res.round(3).to_string())
fig, ax = plt.subplots(figsize=(6.0, 3.4))
for fn, c in [("E", "#1f77b4"), ("E+S", "#d62728")]:
    s = res[res.features == fn]
    ax.plot(s.ratio, s.certified, "-o", color=c, ms=4, label=f"{fn}, any content (guaranteed)")
    ax.plot(s.ratio, s["byte absent"], ":s", color=c, ms=3, label=f"{fn}, padding byte absent")
ax.set_xscale("log", base=2); ax.set_xticks(RATIOS); ax.set_xticklabels([str(r) for r in RATIOS])
ax.set_xlabel("padding size $k/n$ (fraction of the raw section size)"); ax.set_ylabel("share of detections evaded")
ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(out, "Fig5.pdf")); fig.savefig(os.path.join(out, "Fig5.png"), dpi=150)
