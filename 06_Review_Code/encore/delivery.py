"""Bit allocation with measured per-field storage costs, in bytes."""


def frontier(prices, errors, weights, overhead=0, fixed=None):
    """Return non-dominated (bytes, predicted error, allocation) states.

    prices[b][g] and errors[b][g] describe the same encoding. Include fixed
    payloads in overhead; fixed[g] pins a priced group's depth. Depth keys
    are integers. No monotonicity of compressed length is assumed.
    """
    fixed = fixed or {}
    states = [(overhead, 0., {})]
    for group in next(iter(prices.values())):
        depths = [fixed[group]] if group in fixed else sorted(prices)
        options = []
        for depth in depths:
            cost = prices[depth][group]
            loss = weights[group] * errors[depth][group]
            options.extend((size + cost, value + loss, dict(policy, **{group: depth}))
                           for size, value, policy in states)
        states = []
        for item in sorted(options, key=lambda row: row[:2]):
            if not states or item[1] < states[-1][1]:
                states.append(item)
    return states


def select(states, cap, measure=None):
    """Select under a byte cap. Recheck variable headers with the writer.

    For additive prices the solution is exact. With a variable header,
    reduce the estimated limit by the observed excess and encode again.
    """
    limit = cap
    for size, _, policy in reversed(states):
        if size > limit:
            continue
        actual = measure(policy) if measure else size
        if actual <= cap:
            return actual, policy
        limit = size - (actual - cap)
    raise ValueError(f'No feasible allocation under {cap} bytes')
