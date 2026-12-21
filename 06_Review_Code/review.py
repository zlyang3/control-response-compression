"""Command line interface for aligned float renders and measured candidate tables."""
import argparse
import json
from pathlib import Path

import numpy as np

from encore import allocation, delivery, metrics, sensitivity


def score(path, teacher, edges):
    reference = np.load(teacher, allow_pickle=False)
    decoded = np.load(path, allow_pickle=False)
    if any(x.dtype.kind != "f" for x in (reference, decoded)):
        raise ValueError("Use float renders, not display images.")
    pairs = [tuple(int(v) for v in edge.split(":")) for edge in edges]
    s = metrics.paired_scores(decoded, reference, pairs)
    return dict(image_mae=s["S"], endpoint_image_mae=s["Sw"], response_mae=s["R"])


def replay(records):
    """Aggregate per-run MAE and perturbation norm, then share across assets."""
    out = {}
    for name, groups in records.items():
        out[name] = {"groups": {}}
        for group, runs in groups.items():
            signals = {metric: metric for metric in runs[0]["metrics"]}
            out[name]["groups"][group] = {"s": sensitivity.sensitivities_from_runs(runs, signals)}
    first = next(iter(out.values()))["groups"]
    return sensitivity.shared(out, list(out), list(first), list(next(iter(first.values()))["s"]))


def allocate(data):
    """Select a policy from one encoder's error and optional cost measurements."""
    errors = {int(b): row for b, row in data["errors"].items()}
    weights = data["weights"]
    if "bits_per_gaussian" in data:
        costs = {g: {b: weights[g]*row[g] for b, row in errors.items()} for g in weights}
        bits = data["bits_per_gaussian"]
        policy = allocation.allocate(costs, data["channels"], bits, bits=sorted(errors))
        return dict(depths=policy, bits_per_gaussian=allocation.storage(policy, data["channels"]))
    prices = {int(b): row for b, row in data["prices"].items()}
    states = delivery.frontier(prices, errors, weights, data["overhead"], data.get("fixed"))
    size, policy = delivery.select(states, data["byte_cap"])
    return dict(depths=policy, bytes=size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    scr = subs.add_parser("score", help="Image and signed-response errors")
    scr.add_argument("teacher")
    scr.add_argument("decoded")
    scr.add_argument("pairs", nargs="+", help="Zero-based pairs, e.g. 0:1 0:2")
    for name in ("replay", "allocate"):
        subs.add_parser(name).add_argument("input", type=Path, help="JSON file")
    args = parser.parse_args()
    if args.mode == "score":
        result = score(args.decoded, args.teacher, args.pairs)
    else:
        obj = json.loads(args.input.read_text(encoding="utf-8"))
        result = replay(obj) if args.mode == "replay" else allocate(obj)
    print(json.dumps(result, indent=2, allow_nan=False))
