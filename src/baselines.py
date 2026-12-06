"""Baselines for the bound's prediction (added 5 Dec, after the first results; not in analysis/PLAN.md).

For single-winning-move positions and each budget t, compare the bound's prediction "the winning move w is tried
within t simulations" (T_hat <= t, T_hat = max(1, (q_hat/(C p))^2)) with:
  - majority: the more common outcome at that budget;
  - top-prior: tried iff w is the network's top-prior legal move (ignores t);
  - prior threshold: tried iff p >= tau, with tau chosen per budget to maximise agreement on the same data
    (an in-sample, tuned rule using the prior alone, so it favours the baseline).
Reported on all such positions and on those where w is not the top-prior move. Writes results/baselines.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import Oracle  # noqa: E402

FILES = {  # result stem -> (raw file, network key) ; paper's rule only
    **{f"{a}_s{s}": (f"{a}_s{s}", f"{a}_seed_{s}_model_9") for a in ("vanilla", "azal", "a0gb") for s in range(3)},
    **{f"parentqloss_s{s}": (f"parentq_s{s}", f"parentq_seed_{s}_model_9") for s in range(3)},
}


def best_threshold(p, y):
    """Agreement of the best rule 'y_hat = (p >= tau)' over all tau, by sorting; also the tau (midpoint)."""
    order = np.argsort(-p)
    ys = y[order]
    ps = p[order]
    # predicting the top k as tried: agreement = (#tried in top k) + (#not tried in the rest)
    cum_pos = np.concatenate([[0], np.cumsum(ys)])
    total_neg = len(y) - ys.sum()
    neg_in_top = np.arange(len(y) + 1) - cum_pos
    agree = cum_pos + (total_neg - neg_in_top)
    k = int(np.argmax(agree))
    if k == 0:
        tau = float(ps[0]) + 1e-12
    elif k == len(y):
        tau = float(ps[-1])
    else:
        tau = float((ps[k - 1] + ps[k]) / 2)
    return float(agree.max() / len(y)), tau


def main():
    o = Oracle("data/chomp_9x10.npz")
    out = {}
    for stem, (rawname, key) in FILES.items():
        d = dict(np.load(f"results/eval/{stem}_it9.npz"))
        raw = dict(np.load(f"results/raw/{rawname}.npz"))
        budgets = [int(b) for b in d["budgets"]]
        w1 = o.n_win[d["pos"]] == 1
        P = d["pos"][w1]
        T = d["T_w"][w1].astype(float)
        T_hat = raw[f"{key}__T_hat"][P]
        p = raw[f"{key}__p_w1"][P]
        logp = d["logp"]
        top_is_w = np.zeros(len(P), dtype=bool)
        for j, s in enumerate(P):
            lo, hi = o.ptr[s], o.ptr[s + 1]
            acts = o.act[lo:hi]
            k = int(np.argmax(logp[s, acts]))
            top_is_w[j] = bool(o.win[lo + k])
        res = {"budgets": budgets, "n": int(len(P)), "n_not_top": int((~top_is_w).sum())}
        for name, mask in (("all", np.ones(len(P), bool)), ("not_top", ~top_is_w)):
            rows = {"bound": [], "majority": [], "top_prior": [], "prior_threshold": [], "tau": [],
                    "tau_sqrt_t": [], "median_q_hat_over_C": []}
            for t in budgets:
                y = ((T >= 1) & (T <= t))[mask]
                rows["bound"].append(float(((T_hat[mask] <= t) == y).mean()))
                rows["majority"].append(float(max(y.mean(), 1 - y.mean())))
                rows["top_prior"].append(float((top_is_w[mask] == y).mean()))
                acc, tau = best_threshold(p[mask], y)
                rows["prior_threshold"].append(acc)
                rows["tau"].append(tau)
                rows["tau_sqrt_t"].append(tau * float(np.sqrt(t)))
                qh = raw[f"{key}__q_hat"][P][mask]
                rows["median_q_hat_over_C"].append(float(np.nanmedian(qh)) / 2.0)
            res[name] = rows
        out[stem] = res
        nt = res["not_top"]
        print(stem, "not_top n", res["n_not_top"], "bound", [round(x, 3) for x in nt["bound"]], "thr",
              [round(x, 3) for x in nt["prior_threshold"]], "tau*sqrt(t)", [round(x, 3) for x in nt["tau_sqrt_t"]],
              "med q/C", round(nt["median_q_hat_over_C"][0], 3), flush=True)
    with open("results/baselines.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
