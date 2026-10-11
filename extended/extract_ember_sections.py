"""Extract first-section header features from EMBER raw feature files (jsonl).

Purpose: external validation of the PE Section Headers results on a large public benchmark.
The output is a small CSV (one row per labelled sample) that can be shared and analysed.

Usage (on a machine with the EMBER files downloaded and extracted):
    python extract_ember_sections.py /path/to/ember2018 ember_first_sections.csv

The folder must contain the EMBER jsonl files (train_features_*.jsonl, test_features.jsonl).
Only the standard library is used. Unlabelled samples (label == -1) are skipped.

Output columns:
    sha256, label (1 malicious, 0 benign), appeared (YYYY-MM), avclass (family, malicious only),
    subset (train/test), n_sections, entry_section, first_name, first_size (raw), first_vsize,
    first_entropy, max_entropy, mean_entropy, n_high_entropy (>7.2), total_raw
"""
import csv, glob, json, os, sys

def main(folder, out_path):
    files = sorted(glob.glob(os.path.join(folder, "*features*.jsonl")))
    if not files:
        sys.exit(f"no *features*.jsonl files in {folder}")
    cols = ["sha256", "label", "appeared", "avclass", "subset", "n_sections", "entry_section",
            "first_name", "first_size", "first_vsize", "first_entropy",
            "max_entropy", "mean_entropy", "n_high_entropy", "total_raw"]
    n_in = n_out = n_nosec = 0
    with open(out_path, "w", newline="") as fo:
        w = csv.writer(fo); w.writerow(cols)
        for fn in files:
            subset = "test" if "test" in os.path.basename(fn) else "train"
            with open(fn) as fi:
                for line in fi:
                    n_in += 1
                    r = json.loads(line)
                    if n_in == 1:
                        missing = [k for k in ("sha256", "label", "appeared", "section") if k not in r]
                        if missing:
                            sys.exit(f"unexpected format, missing keys {missing}; keys found: {sorted(r)}")
                    if r.get("label", -1) == -1:
                        continue
                    secs = (r.get("section") or {}).get("sections") or []
                    if not secs:
                        n_nosec += 1
                        continue
                    f0 = secs[0]
                    ents = [s.get("entropy", 0.0) for s in secs]
                    w.writerow([r["sha256"], r["label"], r.get("appeared", ""), r.get("avclass", ""), subset,
                                len(secs), (r.get("section") or {}).get("entry", ""),
                                f0.get("name", ""), f0.get("size", ""), f0.get("vsize", ""), f0.get("entropy", ""),
                                max(ents), sum(ents) / len(ents), sum(e > 7.2 for e in ents),
                                sum(s.get("size", 0) for s in secs)])
                    n_out += 1
            print(f"{fn}: done ({n_out} rows so far)", flush=True)
    print(f"read {n_in} records, wrote {n_out} labelled rows, skipped {n_nosec} labelled samples without sections")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
