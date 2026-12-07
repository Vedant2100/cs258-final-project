"""Rebuild the two generator inputs from public sources and verify them against DATA_MANIFEST.json.

  python -m stalestream.fetch_inputs --out-dir <S>/data

Writes MQuAKE-CF-3k-v2.json (princeton-nlp/MQuAKE) and factconsolidation_6k_subjects.json, plus the
MemoryAgentBench Conflict_Resolution parquet used for the FactConsolidation transfer eval. The subject
list is every MQuAKE requested_rewrite subject that occurs as a substring of the raw
factconsolidation_mh_6k context (row 0 of Conflict_Resolution), sorted, json.dumps defaults. This
definition was recovered on 2026-11-17 by matching the committed sha256 (the BCC file was lost).
Needs pandas + pyarrow. Exits nonzero if either file differs from the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

MQUAKE_URL = "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json"
MAB_URL = ("https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/"
           "Conflict_Resolution-00000-of-00001.parquet")
REPO = Path(__file__).resolve().parent.parent


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(url: str, dest: Path) -> None:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url) as r:
            dest.write_bytes(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    import pandas as pd

    mq_p = a.out_dir / "MQuAKE-CF-3k-v2.json"
    mab_p = a.out_dir / "MemoryAgentBench" / "Conflict_Resolution-00000-of-00001.parquet"
    sub_p = a.out_dir / "factconsolidation_6k_subjects.json"
    fetch(MQUAKE_URL, mq_p)
    fetch(MAB_URL, mab_p)
    df = pd.read_parquet(mab_p)
    assert df["metadata"].iloc[0]["qa_pair_ids"][0] == "factconsolidation_mh_6k_no0"
    ctx = df["context"].iloc[0]
    subjects = {r["subject"] for c in json.loads(mq_p.read_text()) for r in c["requested_rewrite"]}
    sub_p.write_text(json.dumps(sorted(s for s in subjects if s in ctx)))

    manifest = json.loads((REPO / "DATA_MANIFEST.json").read_text())["files"]
    ok = True
    for p in (mq_p, sub_p):
        same = manifest[f"data/{p.name}"]["sha256"] == sha256(p)
        ok &= same
        print(f"{p.name}: {'IDENTICAL' if same else 'DIFFERS'} (manifest sha256)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
