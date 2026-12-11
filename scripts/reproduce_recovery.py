"""Rebuild and check the paper's recovery counts from one row per problem and inference seed."""
import csv
from collections import Counter, defaultdict
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ("numerical", "structural", "joint")


def collections(row):
    if row["source"] == "canonical_feynman120":
        yield "120 AI Feynman problems"
        if "feynman_classic100" in row["subset"].split(","):
            yield "100 classic AI Feynman problems"
        else:
            yield "20 additional AI Feynman problems"
    else:
        yield "1,330 benchmark problems"
        if row["source"] == "nonphys352":
            yield "352 cross-domain problems"
        else:
            yield "978 physical-source problems"
            if row["subset"] == "physics797":
                yield "797 core physics problems"


def main():
    totals = defaultdict(Counter)
    seen = set()
    with (RESULTS / "run-outcomes.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = row["method"], row["problem"], row["seed"]
            if key in seen or key[2] not in {"11", "23", "37"}:
                raise ValueError(f"Invalid or duplicate run: {key}")
            seen.add(key)
            outcomes = {k: int(row[k]) for k in METRICS}
            if not set(outcomes.values()) <= {0, 1} or outcomes["joint"] > min(outcomes.values()):
                raise ValueError(f"Inconsistent outcomes: {key}")
            for collection in collections(row):
                counts = totals[collection, row["method"]]
                counts["runs"] += 1
                counts.update(outcomes)

    with (RESULTS / "benchmark-recovery.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["collection"], row["method"]
            expected = {k: int(row[k]) for k in ("runs", *METRICS)}
            if totals[key] != expected:
                raise ValueError(f"{key}: expected {expected}, found {dict(totals[key])}")
            print(f"{key[0]} | {key[1]} | {expected['joint']}/{expected['runs']} joint recoveries")


if __name__ == "__main__":
    main()
