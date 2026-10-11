"""
vt_relabel_check.py -- re-check doubtful labels on VirusTotal with a stricter threshold.

Checks the benign records with high first-section entropy (the group examined in the
thesis) and reports how many would change label at different engine thresholds.
Run locally: the VirusTotal API is not reachable from the analysis environment.

    pip install pandas requests
    python vt_relabel_check.py pe_section_headers.csv --api-key YOUR_KEY

Public API limits: 4 requests/minute, 500/day. The script waits 15 s between calls
and caches answers in vt_cache.json, so it can be stopped and resumed.
"""
import argparse, json, os, time
import pandas as pd
import requests

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--api-key", required=True)
    ap.add_argument("--min-entropy", type=float, default=6.75)
    ap.add_argument("--sleep", type=float, default=15.0)
    a = ap.parse_args()

    df = pd.read_csv(a.csv).drop_duplicates()
    target = df[(df.malware == 0) & (df.entropy > a.min_entropy)].drop_duplicates("hash")
    print(f"benign records with entropy > {a.min_entropy}: {len(target)}")

    cache_file = "vt_cache.json"
    cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}
    for i, h in enumerate(target.hash):
        if h in cache:
            continue
        r = requests.get(f"https://www.virustotal.com/api/v3/files/{h}", headers={"x-apikey": a.api_key})
        if r.status_code == 404:
            cache[h] = None
        elif r.ok:
            st = r.json()["data"]["attributes"]["last_analysis_stats"]
            cache[h] = {"malicious": st.get("malicious", 0),
                        "engines": sum(st.get(k, 0) for k in ("malicious", "suspicious", "undetected", "harmless"))}
        else:
            print(f"error {r.status_code} on {h}; stopping (resume later)"); break
        json.dump(cache, open(cache_file, "w"))
        print(f"[{i + 1}/{len(target)}] {h}: {cache[h]}")
        time.sleep(a.sleep)

    rows = [{"hash": h, **(v or {"malicious": None, "engines": None})} for h, v in cache.items() if h in set(target.hash)]
    res = pd.DataFrame(rows)
    res.to_csv("vt_relabel_results.csv", index=False)
    found = res.dropna()
    print(f"\nfound on VirusTotal: {len(found)} / {len(res)}")
    for t in [1, 3, 5, 10]:
        print(f"flagged by >= {t:2d} engines: {(found.malicious >= t).sum()}")
    print("\nFor the paper, use the >= 5 count as the number of label changes.")

if __name__ == "__main__":
    main()
