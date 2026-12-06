"""Numerical check of the first-visit bound for PUCT with loss-valued unvisited moves.

One node, k children with priors P (sum 1), selection rule of the paper's code:
    U(a) = Q(a) + C * P(a) * sqrt(N) / (1 + n(a)),   Q(a) = 0 while n(a) = 0,
N = t at simulation t (the root starts at 1). Children other than w get values in [q_lo, q_hi] when visited
(fixed per child, or redrawn at every visit). Checks, for every trial,
    (a) C * p * sqrt(T) >= max Q of the children visited before T   (exact, from the run)
    (b) T <= ceil((2 q_hi / (C p))^2) + 2 (1 - p) / p
and reports how close T is to (q/(Cp))^2 when all the others share one value q.
"""
import math
import sys
import numpy as np


def first_visit(P, w, C, q_of, rng, tmax=10**7):
    k = len(P)
    n = np.zeros(k)
    Q = np.zeros(k)
    t = 0
    while t < tmax:
        t += 1
        U = Q + C * P * math.sqrt(t) / (1 + n)
        a = int(np.argmax(U))  # first maximum, like the paper's strict '>' scan
        if a == w:
            visited = n > 0
            qmax = Q[visited].max() if visited.any() else 0.0
            return t, qmax
        n[a] += 1
        Q[a] = q_of(a, rng)
    return None, None


def main(seed=0, trials=2000):
    rng = np.random.default_rng(seed)
    C = 2.0
    worst_a, worst_b, ratios = math.inf, math.inf, []
    for trial in range(trials):
        k = int(rng.integers(2, 91))
        P = rng.dirichlet(np.full(k, float(rng.choice([0.1, 0.3, 1.0, 3.0]))))
        P = np.maximum(P, 1e-4); P /= P.sum()
        ok = np.flatnonzero(P >= 0.005)  # keeps the upper bound below ~4e4 simulations
        if len(ok) == 0:
            continue
        w = int(rng.choice(ok))
        p = P[w]
        q_lo, q_hi = sorted(rng.uniform(0, 1, 2))
        mode = trial % 3
        fixed = rng.uniform(q_lo, q_hi, k)
        if mode == 0:
            q_of = lambda a, r: fixed[a]
        elif mode == 1:
            q_of = lambda a, r: r.uniform(q_lo, q_hi)
        else:  # all others share one value: tightness of the lower bound
            q_hi = q_lo
            q_of = lambda a, r: q_lo
        T, qmax = first_visit(P, w, C, q_of, rng)
        assert T is not None
        slack_a = C * p * math.sqrt(T) - qmax          # must be >= 0
        upper = math.ceil((2 * q_hi / (C * p)) ** 2) + 2 * (1 - p) / p
        slack_b = upper - T                              # must be >= 0
        worst_a = min(worst_a, slack_a)
        worst_b = min(worst_b, slack_b)
        lead = (q_lo / (C * p)) ** 2
        if mode == 2 and P.max() > p and lead >= 10 / p:  # regime where the square term dominates
            ratios.append(T / lead)
    print(f"trials {trials}: min slack (a) {worst_a:.3g}, min slack (b) {worst_b:.3g} (both must be >= 0)")
    r = np.array(ratios)
    print(f"equal-value trials, (q/(Cp))^2 >= 10/p, w not the top prior: T / (q/(Cp))^2 in [{r.min():.3f}, {r.max():.3f}], median {np.median(r):.3f}, n = {len(r)}")


if __name__ == "__main__":
    main(*(int(x) for x in sys.argv[1:]))
