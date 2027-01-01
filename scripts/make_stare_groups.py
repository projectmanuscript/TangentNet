"""configs/stare_groups.json (pathological vs normal) from the STARE diagnosis file, by script."""

import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse(path):
    out = {}
    for line in open(path, encoding="latin-1"):
        m = re.match(r"\s*(im\d{4})\s+([\d ]+)\s*(.*)", line)
        if m:
            codes = m.group(2).split()
            out[m.group(1)] = dict(codes=codes, text=m.group(3).strip(), normal=codes[0] == "0")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--diagnoses", required=True)
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache", "stare"))
    ap.add_argument("--out", default=os.path.join(ROOT, "configs", "stare_groups.json"))
    a = ap.parse_args()
    d = parse(a.diagnoses)
    ids = (
        [r["id"] for r in json.load(open(os.path.join(a.cache, "index.json")))]
        if os.path.exists(os.path.join(a.cache, "index.json"))
        else sorted(d)
    )
    groups = dict(
        normal=sorted(i for i in ids if d.get(i, {}).get("normal")),
        pathological=sorted(i for i in ids if i in d and not d[i]["normal"]),
        source=os.path.basename(a.diagnoses),
    )
    missing = [i for i in ids if i not in d]
    if missing:
        sys.exit(f"no diagnosis for {missing}")
    json.dump(groups, open(a.out, "w"), indent=1)
    print(f"{a.out}: {len(groups['normal'])} normal, {len(groups['pathological'])} pathological")


if __name__ == "__main__":
    main()
