"""One worked example from the scoring records (README, "An example").

Takes the long-budget records of one network (positions with exactly one winning move, searched to 1,600
simulations), keeps the positions where the winning move w is first tried after simulation 200 (--split) but by
1,600, and for each computes w's prior p (from the checkpoint, as the search sees it at the root with noise off),
the value q of the best move tried before w (q_at_T), and the lower bound (q / (C p))^2 on w's first try. Prints
the position whose ratio T_w / bound is the median of these, and writes results/example.json. Not pre-registered
(added 5 Dec).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import Oracle, load_paper_modules  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-src", default="paper")
    ap.add_argument("--oracle", default="data/chomp_9x10.npz")
    ap.add_argument("--checkpoint", default="runs/vanilla/seed_0/model_9.pt")
    ap.add_argument("--records", default="results/eval_long/vanilla_s0_it9_long.npz")
    ap.add_argument("--out", default="results/example.json")
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--split", type=int, default=200, help="keep first tries after this budget")
    a = ap.parse_args()
    torch.set_num_threads(1)

    o = Oracle(a.oracle)
    chomp_mod, _, resnet_mod = load_paper_modules(a.paper_src)
    game = chomp_mod.Chomp(o.H, o.W)
    model = resnet_mod.ResNet(game, 4, 64, torch.device("cpu"))
    model.load_state_dict(torch.load(a.checkpoint, map_location="cpu"))
    model.eval()

    d = dict(np.load(a.records))
    budgets = [int(b) for b in d["budgets"]]
    i200 = budgets.index(a.split)
    rows = []
    for k, (i, T, q, w) in enumerate(zip(d["pos"], d["T_w"], d["q_at_T"], d["w_first"])):
        i, T, w = int(i), int(T), int(w)
        if o.n_win[i] != 1 or not (a.split < T <= budgets[-1]) or not np.isfinite(q):
            continue
        rows.append((k, i, T, float(q), w))
    boards = np.stack([o.board(i) for _, i, _, _, _ in rows])
    with torch.no_grad():
        logits, value = model(torch.tensor(game.get_encoded_state(boards), dtype=torch.float32))
    prob = torch.softmax(logits, dim=1).numpy()
    out = []
    for (k, i, T, q, w), pr in zip(rows, prob):
        legal = o.legal_actions(i)
        p_all = pr[legal] / pr[legal].sum()
        p = float(p_all[legal.index(w)])
        bound = (q / (a.C * p)) ** 2
        top_prior = legal[int(np.argmax(p_all))]
        out.append({"k": k, "pos": i, "profile": [int(x) for x in o.profiles[i]], "n_legal": len(legal),
                    "w": w, "w_rc": [w // o.W, w % o.W], "p": p, "q": q, "lower_bound": bound, "T_w": T,
                    "ratio": T / bound, "top_prior": top_prior, "top_prior_p": float(p_all.max()),
                    "top_at_split": int(d["top"][k, i200]), "score_at_split": a.C * p * a.split ** 0.5})
    ratios = np.array([r["ratio"] for r in out])
    med = out[int(np.argsort(ratios)[len(ratios) // 2])]
    summary = {"network": a.checkpoint, "records": a.records, "split": a.split, "n_tried_after_split": len(out),
               "ratio_quartiles": [float(x) for x in np.percentile(ratios, [25, 50, 75])],
               "share_ratio_ge_1": float((ratios >= 1 - 1e-9).mean()), "example": med}
    print(json.dumps(summary, indent=1))
    with open(a.out, "w") as fh:
        json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
