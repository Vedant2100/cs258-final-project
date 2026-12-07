"""Build the StaleStream v4 dataset in a Hugging Face-loadable layout, locally (no Hub upload).

Input is the staged v4 data (data/v4 and data/v4_fresh, produced by scripts/core/data_v4.sh). Every input file is
checked against DATA_MANIFEST.json before anything is written. Output, per split, is one JSONL file with the columns

  episode_id   str
  sessions     list[list[str]]   the stream the writer sees, one list of lines per session
  questions    list[str]         the eight questions put to the reader after the last session
  answers      list[str]         gold answers ("unknown" for the abstention question)
  categories   list[str]         conflict / stable / multihop / abstain, one per question

plus value_aliases.json and the dataset card (README.md). `questions`, `answers` and `categories` are reward-side
columns: a writer must see only `sessions`. With --with-hidden the full generator record (slot truth, difficulty tags,
unreliable source, prefix truth) is kept as a JSON string column `hidden`, for analysis only.

  python scripts/build_hf_dataset.py --data ~/stalestream-data/node_full/data --out build/stalestream_v4
  datasets.load_dataset("json", data_files={"train": "build/stalestream_v4/train.jsonl", ...})
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"train": "v4/train_2s.jsonl", "validation": "v4/val.jsonl", "test": "v4/test.jsonl",
          "test_fresh": "v4_fresh/test.jsonl"}
ALIASES = "v4/value_aliases.json"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="directory holding v4/ and v4_fresh/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--with-hidden", action="store_true")
    a = ap.parse_args()
    manifest = json.loads((ROOT / "DATA_MANIFEST.json").read_text())["files"]
    for rel in [*SPLITS.values(), ALIASES, "v4_fresh/value_aliases.json"]:
        want = manifest["data/" + rel]["sha256"]
        got = sha256(a.data / rel)
        if got != want:
            raise SystemExit(f"{rel}: sha256 {got} does not match DATA_MANIFEST.json ({want})")
    a.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, rel in SPLITS.items():
        n = 0
        with (a.out / f"{split}.jsonl").open("w") as out:
            for line in (a.data / rel).open():
                ep = json.loads(line)
                h = ep["hidden"]
                row = {"episode_id": ep["episode_id"], "sessions": ep["sessions"], "questions": ep["questions"],
                       "answers": h["answers"], "categories": h["categories"]}
                if a.with_hidden:
                    row["hidden"] = json.dumps(h)
                out.write(json.dumps(row) + "\n")
                n += 1
        counts[split] = n
    shutil.copyfile(a.data / ALIASES, a.out / "value_aliases.json")
    shutil.copyfile(ROOT / "DATASET_CARD.md", a.out / "README.md")
    files = {p.name: sha256(p) for p in sorted(a.out.iterdir()) if p.is_file()}
    (a.out / "build_manifest.json").write_text(json.dumps({"episodes": counts, "with_hidden": a.with_hidden,
                                                           "sha256": files}, indent=1) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
