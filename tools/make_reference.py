#!/usr/bin/env python3
"""Build template/reference.json from result JSONs: per test and slot, the median over the cards whose spare
is unused (binning mask = the spare's own bit). All cards must be the same product at the same clock.

    tools/make_reference.py runs/accel*.json [--source "median of 5 HL-225 cards with the spare unused, 2026-12-13"]
"""
import argparse
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPARE_ONLY = 1 << 24


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results", nargs="+")
    ap.add_argument("--source", help="how the reference was measured (shown in reports)")
    ap.add_argument("--out", default=os.path.join(ROOT, "template", "reference.json"))
    a = ap.parse_args()
    docs = []
    for p in a.results:
        with open(p) as f:
            d = json.load(f)
        b = d.get("binning")
        if not d.get("tests") or not b:
            print(f"{p}: no tests or no binning, skipped")
        elif b["tpc_binning_mask"] != SPARE_ONLY:
            print(f"{p}: spare in use (mask 0x{b['tpc_binning_mask']:x}), skipped")
        else:
            docs.append(d)
    if len(docs) < 3:
        raise SystemExit(f"{len(docs)} healthy cards: want at least 3")
    kinds = {(d["card"], d["clock_mhz"][0]) for d in docs}
    if len(kinds) != 1:
        raise SystemExit(f"mixed products or clocks: {sorted(kinds)}")
    card, clock = kinds.pop()
    ref = {"card": card, "clock_mhz": clock, "source": a.source or f"median of {len(docs)} {card} cards with the spare unused", "tests": {}}
    for t in docs[0]["tests"]:
        ref["tests"][t] = {kind: [round(statistics.median(d["tests"][t][kind + "_us"][str(i)] for d in docs), 1) for i in range(24)] for kind in ("solo", "all")}
    with open(a.out, "w") as f:
        json.dump(ref, f, separators=(",", ":"))
    print(f"{a.out}: {len(docs)} cards, {card} at {clock} MHz, tests {', '.join(ref['tests'])}")


if __name__ == "__main__":
    main()
