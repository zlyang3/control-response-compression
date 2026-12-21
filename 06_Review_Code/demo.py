"""Small synthetic CPU example. No assets, downloads, external codecs or GPUs."""
import struct
import numpy as np
from encore import allocation, delivery, metrics, sensitivity
from encore.domains import HRAvatarDomain

# Two artificial RGB fields with three channels each. No 3D model is loaded.
CHANNELS = {"offset": 3, "gain": 3}
SHAPE = (8, 8, 3)
DOMAIN = HRAvatarDomain()  # both synthetic fields use the identity domain
SEEDS = [3001, 3002, 3003]


def fields(seed):
    rng = np.random.default_rng(seed)
    return {k: rng.uniform(-0.2, 0.2, SHAPE).astype(np.float32) for k in CHANNELS}


def render(asset, controls):
    base = asset["offset"].astype(np.float64) + 0.5
    return np.stack([base + c * asset["gain"].astype(np.float64) for c in controls])


def encode(x, bits):
    # Stand-in scalar stream: depth + two float32 bounds + packed indices.
    lo, hi = float(x.min()), float(x.max())
    steps = 2**bits - 1
    codes = np.rint((x.astype(float) - lo) * steps / (hi - lo)).astype(np.uint32)
    binary = (codes.reshape(-1, 1) >> np.arange(bits)) & 1
    return struct.pack("<Bff", bits, lo, hi) + np.packbits(binary).tobytes()


def decode(stream):
    bits, lo, hi = struct.unpack("<Bff", stream[:9])
    binary = np.unpackbits(np.frombuffer(stream[9:], np.uint8), count=int(np.prod(SHAPE))*bits)
    codes = binary.reshape(-1, bits) @ (1 << np.arange(bits))
    return (lo + codes.reshape(SHAPE) * (hi-lo) / (2**bits-1)).astype(np.float32)


def calibrate_one(asset):
    controls = [0, 0.25, 0.5, 1]
    teacher = render(asset, controls)
    def measure(k, perturbed):
        pred = render({**asset, k: perturbed}, controls)
        return metrics.paired_scores(pred, teacher, [(0, 1), (0, 2), (0, 3)])
    amp = {k: DOMAIN.err(k, decode(encode(x, 10)), x) for k, x in asset.items()}
    return sensitivity.calibrate(list(CHANNELS), asset, DOMAIN, amp, SEEDS, measure,
                                 {k: k for k in ("S", "Sw", "R")}, log=lambda _: None)


def main():
    records = {i: calibrate_one(fields(i)) for i in range(3)}
    weights = sensitivity.shared(records, list(records), list(CHANNELS), ["S", "Sw", "R"])
    target = fields(4)
    table, prices = {}, {}
    for b in allocation.BITS:
        packets = {k: encode(x, b) for k, x in target.items()}
        prices[b] = {k: len(v) for k, v in packets.items()}
        table[b] = {"e": {k: DOMAIN.err(k, decode(packets[k]), x) for k, x in target.items()},
                    "param": {k: DOMAIN.pnorm(k, decode(packets[k]), x) for k, x in target.items()}}
    budget = 10 * sum(CHANNELS.values())
    cap = sum(prices[10].values())
    controls = [-0.75, -0.1, 0.8]  # held out of calibration
    ref = render(target, controls)
    print("Synthetic CPU check only. Field order: offset, gain.")
    print("Guide   bits    bytes    image MAE    response MAE")
    for guide in ["P", "S", "Sw", "R"]:
        cost = (allocation.table_cost(table, "param", CHANNELS) if guide == "P"
                else allocation.weighted_cost(weights[guide], table, CHANNELS))
        policy = allocation.allocate(cost, CHANNELS, budget)
        loss = {b: {k: cost[k][b] for k in CHANNELS} for b in prices}
        states = delivery.frontier(prices, loss, dict.fromkeys(CHANNELS, 1.0))
        size, byte_policy = delivery.select(states, cap)
        # The illustrative payload is linear in bit depth, unlike compressed streams.
        assert allocation.storage(policy, CHANNELS) == budget and byte_policy == policy
        streams = {k: encode(target[k], b) for k, b in byte_policy.items()}
        assert sum(map(len, streams.values())) == size <= cap
        decoded = {k: decode(v) for k, v in streams.items()}
        result = metrics.paired_scores(render(decoded, controls), ref, [(0, 1), (0, 2)])
        print(f"{guide:4} {policy['offset']:3}/{policy['gain']:<3} {size:6}    "
              f"{result['S']:.6e}  {result['R']:.6e}")


if __name__ == "__main__":
    main()
