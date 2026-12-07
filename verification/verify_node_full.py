"""Verify the full node02 fetch (pull_full.sh) and write VERIFIED_OK only if every check passes (CPU, read-only
apart from that one file).

Checks: the fetch job ended COMPLETED in sacct; every line of runs/FULL_MANIFEST.sha256 (written on the node before
the copy) matches the home copy; every line of verification/out/node_hashes.txt matches the home copy, i.e. the 8
data files by full sha256 and the 28 adapters by sha256[:16] and byte size (the values recorded in the core
verification). Prints a JSON summary either way and exits 1 on any failure.

  python verification/verify_node_full.py --job JOBID --dest ~/stalestream-data/node_full
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--hashes", type=Path, default=Path(__file__).parent / "out" / "node_hashes.txt")
    a = ap.parse_args()
    D = a.dest
    state = subprocess.run(["sacct", "-j", a.job, "-X", "-n", "-o", "State"], capture_output=True, text=True).stdout.split()
    out = {"job": a.job, "sacct_state": state[0] if state else None}
    man = D / "runs" / "FULL_MANIFEST.sha256"
    bad, n = [], 0
    if man.exists():
        for line in man.read_text().splitlines():
            h, rel = line.split("  ", 1)
            n += 1
            p = D / rel
            if not p.is_file() or sha(p) != h:
                bad.append(rel)
    out.update({"manifest_present": man.exists(), "manifest_files": n, "manifest_mismatches": len(bad),
                "manifest_mismatch_examples": bad[:10]})
    files = [p for sub in ("runs", "data", "logs") for p in (D / sub).rglob("*") if p.is_file()]
    out.update({"files_runs_data_logs": len(files), "bytes_total": sum(p.stat().st_size for p in D.rglob("*") if p.is_file())})
    ad_ok = ad_n = data_ok = data_n = 0
    ad_bad = []
    for line in a.hashes.read_text().splitlines():
        parts = line.split()
        if len(parts) == 3:
            h16, size, rel = parts
            ad_n += 1
            p = D / rel
            if p.is_file() and p.stat().st_size == int(size) and sha(p)[:16] == h16:
                ad_ok += 1
            else:
                ad_bad.append(rel)
        elif len(parts) == 2:
            h, rel = parts
            data_n += 1
            p = D / rel
            data_ok += p.is_file() and sha(p) == h
    out.update({"adapters": f"{ad_ok}/{ad_n}", "adapter_failures": ad_bad, "data_files": f"{data_ok}/{data_n}"})
    ok = (out["sacct_state"] == "COMPLETED" and man.exists() and n > 0 and not bad
          and ad_n == 28 and ad_ok == 28 and data_ok == data_n)
    out["pass"] = ok
    print(json.dumps(out, indent=1))
    if ok:
        (D / "VERIFIED_OK").write_text(json.dumps({k: out[k] for k in ("job", "sacct_state", "files_runs_data_logs",
                                                                       "manifest_files", "bytes_total",
                                                                       "manifest_mismatches", "adapters", "data_files")},
                                                  indent=1) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
