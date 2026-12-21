"""Replay GaussianAvatars bit allocation and summarise measured errors (Fig. 5, Table S2)."""
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from review import allocate, replay


DATA = Path(__file__).resolve().parent / "examples" / "gaussianavatars"
CHANNELS = {"xyz": 3, "features_dc": 3, "features_rest": 45,
            "opacity": 1, "scaling": 3, "rotation": 4}
RATES = (8, 10, 12)
GUIDES = ("S", "Sw", "R")
# Seed and number of whole-identity draws used in Supplementary Table 2.
BOOTSTRAP = {"GSCodec": (1711, 20_000), "Draco": (20261209, 100_000)}


def load(filename):
    return json.loads((DATA / filename).read_text(encoding="utf-8"))


def solve():
    """Use only the calibration trials and the two encoders' candidate measurements."""
    calibration = load("calibration.json")
    nominal = load("nominal_costs.json")
    draco = load("draco_costs.json")
    if set(calibration) & set(nominal) or set(nominal) != set(draco):
        raise ValueError("Expected separate calibration identities and a common test set.")
    weights = replay(calibration)
    decisions = {}
    for identity, errors in nominal.items():
        measured = draco[identity]
        for depth in RATES:
            # GSCodec-based reference: all 59 static channels at the reference depth.
            bits = sum(CHANNELS.values()) * depth
            # Draco reference: position at 16 bits, remaining fields at the reference depth.
            cap = measured["overhead"] + sum(measured["prices"]["16" if g == "xyz" else str(depth)][g]
                                             for g in CHANNELS)
            for guide in GUIDES:
                w = weights[guide]
                key = identity, depth, guide
                nominal_result = allocate(dict(weights=w, errors=errors, channels=CHANNELS,
                                               bits_per_gaussian=bits))
                byte_result = allocate(dict(measured, weights=w, fixed={"xyz": 16}, byte_cap=cap))
                decisions[("GSCodec", *key)] = (bits, nominal_result)
                decisions[("Draco", *key)] = (cap, byte_result)
    return weights, decisions


def compare(decisions):
    """Verify all six depths and the appropriate size constraint for every reference file."""
    with (DATA / "reference_allocations.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    reference = {(r["encoder"], r["identity"], int(r["reference_depth"]), r["criterion"]): r
                 for r in rows}
    if len(reference) != len(rows) or decisions.keys() != reference.keys():
        raise ValueError("Replayed cases and archived cases differ.")
    for encoder in BOOTSTRAP:
        if sum(key[0] == encoder for key in decisions) != 7 * len(RATES) * len(GUIDES):
            raise ValueError(f"{encoder}: expected seven identities at three rates under three criteria")
    for key, (budget, result) in decisions.items():
        row = reference[key]
        expected = {g: int(row[g]) for g in CHANNELS}
        if result["depths"] != expected:
            raise ValueError(f"{key}: selected {result['depths']}, expected {expected}")
        if budget != int(row["budget"]):
            raise ValueError(f"{key}: reference budget mismatch")
        if key[0] == "GSCodec":
            if result["bits_per_gaussian"] != budget:
                raise ValueError(f"{key}: nominal budget not met")
        elif result["bytes"] != int(row["file_bytes"]) or result["bytes"] > budget:
            raise ValueError(f"{key}: delivered size mismatch")
    return reference


def gains(reference, encoder, baseline):
    """Average paired reductions over budgets, then bootstrap whole identities."""
    identities = sorted({k[1] for k in reference if k[0] == encoder})
    by_identity = []
    for identity in identities:
        reductions = []
        for depth in RATES:
            response = reference[encoder, identity, depth, "R"]
            other = reference[encoder, identity, depth, baseline]
            reductions.append([100 * (1 - float(response[k]) / float(other[k]))
                               for k in ("image_mae", "response_mae")])
        by_identity.append([mean(v) for v in zip(*reductions)])
    seed, draws = BOOTSTRAP[encoder]
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(identities), size=(draws, len(identities)))
    samples = np.asarray(by_identity)[indices].mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return np.column_stack((np.mean(by_identity, axis=0), lo, hi))


def reassignment(decisions, depth):
    """Fig. 5c: count only positive changes so each transferred bit counts once."""
    shares = []
    for (encoder, identity, rate, guide), (budget, result) in decisions.items():
        if (encoder, rate, guide) != ("GSCodec", depth, "R"):
            continue
        other = decisions[encoder, identity, rate, "S"][1]["depths"]
        added = sum(n * max(0, result["depths"][g] - other[g]) for g, n in CHANNELS.items())
        shares.append(100 * added / budget)
    return median(shares)


def main():
    weights, decisions = solve()
    print("Shared sensitivities from the calibration identities")
    print("Group                          S            Sw             R    R/S (Fig. 5b)")
    for field in CHANNELS:
        ratio = weights["R"][field] / weights["S"][field]
        print(f"{field:18}" + "".join(f"{weights[g][field]:14.6g}" for g in GUIDES) + f"{ratio:16.4f}")

    reference = compare(decisions)
    print("\nReplayed bit depths and budgets")
    for encoder in BOOTSTRAP:
        count = sum(k[0] == encoder for k in reference)
        detail = "nominal budgets" if encoder == "GSCodec" else "delivered byte counts"
        print(f"{encoder:8} {count}/63 allocations and {detail} matched.")

    print("\nFig. 5c   GSCodec-based median share of the static bit budget reassigned")
    for depth in RATES:
        budget = sum(CHANNELS.values()) * depth
        print(f"{budget} bits per Gaussian: {reassignment(decisions, depth):.1f}%")

    print("\nGaussianAvatars animation: mean MAE reduction (%) [95% CI] from archived render errors")
    print("Table S2  Encoder   Comparison       Image                       Response")
    for panel, baseline in (("a", "S"), ("b", "Sw")):
        for encoder in BOOTSTRAP:
            metrics = gains(reference, encoder, baseline)
            cells = [f"{v:6.2f} [{lo:5.2f}, {hi:5.2f}]" for v, lo, hi in metrics]
            print(f"{panel:10}{encoder:10}R vs {baseline:8}{cells[0]:28}{cells[1]}")


if __name__ == "__main__":
    main()
