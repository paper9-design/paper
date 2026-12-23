"""Extract first-section header features from the EMBER 2018 archive WITHOUT unpacking it.

Same output as extract_ember_sections.py, plus two extra columns (first_props, file_size), read directly
from ember_dataset_2018_2.tar.bz2 in streaming mode: only the archive (about 1.6 GB) and the output CSV
(about 100 MB) need disk space, not the ~9 GB of extracted jsonl files.

Usage:
    python extract_ember_sections_from_tar.py ember_dataset_2018_2.tar.bz2 ember_first_sections.csv

Standard library only. Unlabelled samples (label == -1) are skipped. Takes roughly 20-40 minutes
(bz2 decompression dominates).
"""
import csv, json, os, sys, tarfile

COLS = ["sha256", "label", "appeared", "avclass", "subset", "n_sections", "entry_section",
        "first_name", "first_size", "first_vsize", "first_entropy",
        "max_entropy", "mean_entropy", "n_high_entropy", "total_raw", "first_props", "file_size"]

def lines(f, chunk=1 << 22):
    """Yield text lines from a non-seekable binary stream (tar members in streaming mode)."""
    buf = b""
    while True:
        b = f.read(chunk)
        if not b:
            break
        buf += b
        *full, buf = buf.split(b"\n")
        for l in full:
            if l.strip():
                yield l.decode("utf-8")
    if buf.strip():
        yield buf.decode("utf-8")

def main(archive, out_path):
    n_in = n_out = n_nosec = n_files = 0
    with tarfile.open(archive, mode="r|bz2") as tar, open(out_path, "w", newline="") as fo:
        w = csv.writer(fo); w.writerow(COLS)
        for m in tar:
            base = os.path.basename(m.name)
            if not (m.isfile() and "features" in base and base.endswith(".jsonl")):
                continue
            n_files += 1
            subset = "test" if "test" in base else "train"
            for line in lines(tar.extractfile(m)):
                n_in += 1
                r = json.loads(line)
                if r.get("label", -1) == -1:
                    continue
                sec = r.get("section") or {}
                secs = sec.get("sections") or []
                if not secs:
                    n_nosec += 1
                    continue
                f0 = secs[0]
                ents = [s.get("entropy", 0.0) for s in secs]
                w.writerow([r["sha256"], r["label"], r.get("appeared", ""), r.get("avclass", ""), subset,
                            len(secs), sec.get("entry", ""),
                            f0.get("name", ""), f0.get("size", ""), f0.get("vsize", ""), f0.get("entropy", ""),
                            max(ents), sum(ents) / len(ents), sum(e > 7.2 for e in ents),
                            sum(s.get("size", 0) for s in secs),
                            "|".join(f0.get("props", []) or []), (r.get("general") or {}).get("size", "")])
                n_out += 1
            print(f"{m.name}: done ({n_out} rows so far)", flush=True)
    if not n_files:
        sys.exit("no *features*.jsonl members found in the archive")
    print(f"read {n_in} records from {n_files} files, wrote {n_out} labelled rows, "
          f"skipped {n_nosec} labelled samples without sections")
    # expected for EMBER 2018 v2: 799,920 labelled rows written, 80 skipped

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
