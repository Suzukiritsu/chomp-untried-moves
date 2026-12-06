"""The analysis of analysis/PLAN.md, from the result files. Writes results/analysis.json and prints a digest.

Inputs (paths relative to the repository):
  results/eval/<arm>_s<seed>_it9.npz        all N-positions, budgets 25..400 (merged shards)
  results/eval_long/<arm>_s<seed>_it9_long.npz   5,000 single-winning-move positions, budgets 25..1600
  results/raw/<arm>_s<seed>.npz             raw-network metrics of checkpoints 0..9 (src/raw_metrics.py)
  runs/<arm>/seed_<s>/selfplay_<i>.npz      self-play logs
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import Oracle  # noqa: E402

ARMS = ["vanilla", "azal", "a0gb", "parentq", "vanillapq", "parentqloss", "draw", "c4", "vanilla800",
        "parentq800"]
SEEDS_OF = {"vanilla800": [0], "parentq800": [0]}
NET = {"vanillapq": "vanilla", "parentqloss": "parentq"}  # result arm -> network it scores
SEEDS = [0, 1, 2]
C = 2.0


def _ranks(x):
    """Average ranks (ties share the mean rank), as in Spearman's coefficient."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = _ranks(x), _ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx * ry).sum() / np.sqrt((rx * rx).sum() * (ry * ry).sum()))


def root_prior(o, logp, s, a):
    acts = o.act[o.ptr[s]:o.ptr[s + 1]]
    pr = np.exp(logp[s, acts].astype(np.float64))
    pr /= pr.sum()
    return float(pr[list(acts).index(a)])


def identity_check(o, d):
    Cf = float(d["C"]) if "C" in d else C
    ok = (d["T_w"] >= 1) & ~np.isnan(d["q_at_T"])
    f = d["f_at_T"] if "f_at_T" in d else np.zeros(len(d["pos"]))
    worst, viol = np.inf, 0
    for i in np.flatnonzero(ok):
        p = root_prior(o, d["logp"], int(d["pos"][i]), int(d["w_first"][i]))
        slack = float(f[i]) + Cf * p * np.sqrt(d["T_w"][i]) - float(d["q_at_T"][i])
        worst = min(worst, slack)
        viol += int(slack < -1e-6)
    return {"records": int(ok.sum()), "violations": viol, "min_slack": float(worst)}


def bound_test(o, d, raw, key):
    """PLAN 2 (ii)-(iv) on single-winning-move positions of one result file."""
    budgets = [int(b) for b in d["budgets"]]
    pos = d["pos"]
    w1 = o.n_win[pos] == 1
    P = pos[w1]
    T = d["T_w"][w1].astype(float)
    T_hat = raw[f"{key}__T_hat"][P]
    q_hat = raw[f"{key}__q_hat"][P]
    out = {"n": int(w1.sum()), "budgets": budgets, "visited": [], "predicted": [], "agree": [], "top_win": [],
           "found_pred_secondary": []}
    # value of the winning child as the network sees it, for the secondary prediction
    qw_hat = np.zeros(len(P))
    for j, s in enumerate(P):
        lo, hi = o.ptr[s], o.ptr[s + 1]
        m = lo + int(np.flatnonzero(o.win[lo:hi])[0])
        c = o.child[m]
        qw_hat[j] = (1.0 - float(d["value"][c])) / 2.0  # the result file stores the same checkpoint's values
    for b, t in enumerate(budgets):
        vis = (T >= 1) & (T <= t)
        pred = T_hat <= t
        out["visited"].append(float(vis.mean()))
        out["predicted"].append(float(pred.mean()))
        out["agree"].append(float((vis == pred).mean()))
        out["top_win"].append(float(d["top_is_win"][w1, b].mean()))
        out["found_pred_secondary"].append(float(((T_hat <= t / 2) & (qw_hat > q_hat)).mean()))
    seen = T >= 1
    out["spearman_That_Tw"] = spearman(T_hat[seen], T[seen]) if seen.sum() > 10 else None
    # PLAN 2 (iii) at budget 200
    if 200 in budgets:
        b = budgets.index(200)
        top = d["top_is_win"][w1, b].astype(bool)
        never = ~((T >= 1) & (T <= 200))
        qw, qo = d["q_w_end"][w1], d["q_other_end"][w1]
        # q_w_end/q_other_end are at the end of the longest budget; reported as the end-of-search diagnostic
        undervalued = ~never & ~top & (qw <= qo)
        rest = ~never & ~top & ~(qw <= qo)
        out["errors_at_200"] = {"miss": int((~top).sum()), "never_visited": int((never & ~top).sum()),
                                "visited_undervalued": int(undervalued.sum()), "visited_not_top": int(rest.sum())}
    return out


def selfplay_series(o, arm, seed):
    rows = []
    for i in range(10):
        p = Path(f"runs/{arm}/seed_{seed}/selfplay_{i}.npz")
        if not p.exists():
            break
        d = dict(np.load(p))
        g = o.grundy[d["pos"]]
        N = g != 0
        w1 = N & (o.n_win[d["pos"]] == 1)
        rows.append({
            "it": i, "positions": int(len(g)),
            "z_wrong_N": float((d["z"][N] < 0).mean()), "z_wrong_P": float((d["z"][~N] > 0).mean()),
            "gb_wrong_N": float((d["y_gb"][N] <= 0).mean()), "gb_wrong_P": float((d["y_gb"][~N] >= 0).mean()),
            "pw_net_N": float(np.nanmean(d["pw_net"][N])),
            "w1_never_visited": float((d["T_w"][w1] < 0).mean()), "w1_top_win": float(d["top_is_win"][w1].mean()),
        })
    return rows


def main():
    o = Oracle("data/chomp_9x10.npz")
    res = {"final": {}, "bound": {}, "bound_long": {}, "identity": {}, "selfplay": {}, "raw_by_iteration": {}}
    for arm in ARMS:
        for s in SEEDS_OF.get(arm, SEEDS):
            name = f"{arm}_s{s}"
            net = NET.get(arm, arm)
            rawp = Path(f"results/raw/{net}_s{s}.npz")
            raw = dict(np.load(rawp)) if rawp.exists() else None
            ev = Path(f"results/eval/{name}_it9.npz")
            if ev.exists() and raw is not None:
                d = dict(np.load(ev))  # decompress every array once (NpzFile re-reads on each access)
                key = f"{net}_seed_{s}_model_9"
                b200 = [int(b) for b in d["budgets"]].index(200)
                N = o.grundy != 0
                res["final"][name] = {
                    "first_play": int(d["first_play"]) if "first_play" in d else 0,
                    "search_acc_200": float(d["top_is_win"][:, b200].mean()),
                    "search_acc_by_budget": [float(x) for x in d["top_is_win"].mean(axis=0)],
                    "budgets": [int(b) for b in d["budgets"]],
                    "prior_top_acc": float(raw[f"{key}__top_win"][N].mean()),
                    "value_sign_acc": float(raw[f"{key}__sign_ok"].mean()),
                    "prior_mass_win": float(np.nanmean(raw[f"{key}__pw"])),
                }
                res["bound"][name] = bound_test(o, d, raw, key)
                res["identity"][name] = identity_check(o, d)
            lg = Path(f"results/eval_long/{name}_it9_long.npz")
            if lg.exists() and raw is not None:
                res["bound_long"][name] = bound_test(o, dict(np.load(lg)), raw, f"{net}_seed_{s}_model_9")
            if arm == net:
                res["selfplay"][name] = selfplay_series(o, arm, s)
            if raw is not None and arm == net:
                N = o.grundy != 0
                res["raw_by_iteration"][name] = [
                    {"it": i, "prior_top_acc": float(raw[f"{arm}_seed_{s}_model_{i}__top_win"][N].mean()),
                     "prior_mass_win": float(np.nanmean(raw[f"{arm}_seed_{s}_model_{i}__pw"])),
                     "value_sign_acc": float(raw[f"{arm}_seed_{s}_model_{i}__sign_ok"].mean())}
                    for i in range(10) if f"{arm}_seed_{s}_model_{i}__pw" in raw]
    Path("results").mkdir(exist_ok=True)
    with open("results/analysis.json", "w") as f:
        json.dump(res, f, indent=1)
    for name, v in res["final"].items():
        print(name, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items() if k != "search_acc_by_budget"})
    for name, v in res["bound"].items():
        print("bound", name, "visited", np.round(v["visited"], 3).tolist(), "predicted", np.round(v["predicted"], 3).tolist(),
              "agree", np.round(v["agree"], 3).tolist(), "rho", v["spearman_That_Tw"], v.get("errors_at_200"))
    for name, v in res["identity"].items():
        print("identity", name, v)


if __name__ == "__main__":
    main()
