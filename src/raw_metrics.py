"""Raw-network metrics of checkpoints on every position, and the bound's predicted first-visit time.

For each checkpoint: prior over legal actions (no noise) and value on all positions; per N-position the prior mass on
winning moves and whether the top-prior move wins; value sign accuracy; and, for single-winning-move positions,
p = P(w), q_hat = largest (1 - v(child))/2 over losing moves with prior >= p (0 for the poisoned square), and
T_hat = max(1, (q_hat / (C p))^2), as fixed in analysis/PLAN.md Sec. 2 (ii).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import Oracle, load_paper_modules  # noqa: E402
from evaluate import network_table  # noqa: E402


def predicted(o, logp, val, C=2.0):
    n = o.n
    Nmask = o.grundy != 0
    pw = np.full(n, np.nan)
    top_win = np.zeros(n, np.int8)
    T_hat = np.full(n, np.nan)
    q_hat = np.full(n, np.nan)
    p_w1 = np.full(n, np.nan)
    for s in range(n):
        lo, hi = o.ptr[s], o.ptr[s + 1]
        acts = o.act[lo:hi]
        pr = np.exp(logp[s, acts].astype(np.float64))
        pr /= pr.sum()
        win = o.win[lo:hi]
        if not Nmask[s]:
            continue
        pw[s] = pr[win].sum()
        top_win[s] = int(win[int(np.argmax(pr))])  # first maximum in action order
        if win.sum() == 1:
            j = int(np.flatnonzero(win)[0])
            p = pr[j]
            best = 0.0
            for m in range(hi - lo):
                if win[m] or pr[m] < p:
                    continue
                c = o.child[lo + m]
                qb = 0.0 if c < 0 else (1.0 - float(val[c])) / 2.0
                best = max(best, qb)
            q_hat[s] = best
            p_w1[s] = p
            T_hat[s] = max(1.0, (best / (C * p)) ** 2)
    sign_ok = np.where(Nmask, val > 0, val < 0)
    return {"pw": pw, "top_win": top_win, "T_hat": T_hat, "q_hat": q_hat, "p_w1": p_w1, "sign_ok": sign_ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-src", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("checkpoints", nargs="+")
    a = ap.parse_args()
    torch.set_num_threads(1)
    o = Oracle(a.oracle)
    chomp_mod, _, resnet_mod = load_paper_modules(a.paper_src)
    game = chomp_mod.Chomp(o.H, o.W)
    rows = {}
    for ck in a.checkpoints:
        model = resnet_mod.ResNet(game, a.blocks, a.hidden, torch.device("cpu"))
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model.eval()
        logp, val = network_table(model, game, o)
        r = predicted(o, logp, val, C=a.C)
        key = str(Path(ck).parent.parent.name) + "_" + Path(ck).parent.name + "_" + Path(ck).stem
        for k, v in r.items():
            rows[f"{key}__{k}"] = v
        N = o.grundy != 0
        print(key, f"prior mass on winning {np.nanmean(r['pw']):.3f}", f"top-prior wins {r['top_win'][N].mean():.3f}",
              f"value sign {r['sign_ok'].mean():.3f}", flush=True)
    np.savez_compressed(a.out, **rows)


if __name__ == "__main__":
    main()
