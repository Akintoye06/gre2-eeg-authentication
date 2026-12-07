"""
check_numbers.py — Step 6: consistency check for Comment 1.1.

Scans the manuscript's .tex files for every percentage / pp value and lists
where each appears. Run it before submission:

    python check_numbers.py /path/to/overleaf_project
    python check_numbers.py paper/ --stale 83.70 83.46 75.00 59.77 16.24

--stale lists values from the submitted version that must not survive the
revision (or must survive only where you deliberately cite the old number).
Writes number_audit.csv next to the manuscript.
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import pandas as pd

NUM = re.compile(r"(?<![\w.])(\d{1,3}\.\d{1,2})\s*(\\%|%|\s?pp\b|\s?percentage points)")


def scan(root: str) -> pd.DataFrame:
    rows = []
    files = [root] if root.endswith(".tex") else glob.glob(os.path.join(root, "**", "*.tex"), recursive=True)
    for f in files:
        with open(f, encoding="utf-8", errors="ignore") as fh:
            for ln, line in enumerate(fh, 1):
                if line.lstrip().startswith("%"):
                    continue
                for m in NUM.finditer(line):
                    s = max(0, m.start() - 50)
                    rows.append({"value": m.group(1), "unit": m.group(2).strip().replace("\\", ""),
                                 "file": os.path.relpath(f, root if os.path.isdir(root) else os.path.dirname(f)),
                                 "line": ln, "context": line[s:m.end() + 30].strip()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--stale", nargs="*", default=["83.70", "83.46", "75.00", "59.77", "16.24"])
    a = ap.parse_args()
    df = scan(a.root)
    if df.empty:
        print("No percentages found.")
        return
    out = os.path.join(a.root if os.path.isdir(a.root) else os.path.dirname(a.root), "number_audit.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} values, {df['value'].nunique()} distinct -> {out}\n")
    print("Most repeated values (check each occurrence agrees):")
    print(df["value"].value_counts().head(25).to_string())
    hits = df[df["value"].isin(a.stale)]
    print(f"\nStale values from the submitted version: {len(hits)} occurrence(s)")
    for r in hits.itertuples():
        print(f"  {r.value}{r.unit}  {r.file}:{r.line}  ...{r.context}...")


if __name__ == "__main__":
    main()
