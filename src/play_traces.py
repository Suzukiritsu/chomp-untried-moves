"""The paper's trace games (arXiv:2607.08984, Table 1; play.py of the release, mode "ava"), played by our final networks.

The final network of a run plays both sides from the full board. At every ply the authors' single-game MCTS.search
runs from the current position, with root noise as in their play.py (Dirichlet, epsilon 0.25, alpha 0.3) and with the
run's own search rule, exploration constant C and number of simulations (read from its config.json), and the
most-visited move is played (np.argmax of the visit shares, as play.py does). Game g of a run uses numpy and torch
seed g. A ply is labeled when its position is winning (Grundy number not 0), and it follows the oracle when the move
played wins; the measures are those of traces.py (Perfect, Match, Chain, FirstFail), pooled over a run's seeds as in
the paper. For every ply it also records, from the search tree, whether a winning move was tried and the best value
the search gave a winning and a losing move by the end of the search (the paper's [0, 1] scale).

  play:  python src/play_traces.py play --run runs/vanilla/seed_0 --games 100 --out results/play_traces/vanilla_s0.npz
  score: python src/play_traces.py score --dir results/play_traces --out results/play_traces.json

Not pre-registered: added on 5 Dec, because the games behind traces.py (training self-play, sampled at temperature
1.25) are not the paper's trace games.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import Oracle, child_q, install_first_play_rule, load_paper_modules  # noqa: E402
from traces import measures  # noqa: E402

FIELDS = ("game", "ply", "pos", "action", "action_is_win", "w_tried", "q_w_end", "q_other_end")


def capture_roots(mcts_mod):
    """Keep the last search root (the node built without a parent) as Node._last_root. Reads only."""
    Node = mcts_mod.Node
    if getattr(Node, "_root_capture", False):
        return
    original = Node.__init__

    def init(self, *a, **k):
        original(self, *a, **k)
        if self.parent is None:
            Node._last_root = self

    Node.__init__ = init
    Node._root_capture = True


def last_model(run):
    for i in range(9, -1, -1):
        p = Path(run) / f"model_{i}.pt"
        if p.exists():
            return i, p
    raise FileNotFoundError(f"no model_*.pt in {run}")


def play(a):
    cfg = json.load(open(Path(a.run) / "config.json"))
    oracle = Oracle(cfg["oracle"] if a.oracle is None else a.oracle)
    chomp_mod, mcts_mod, resnet_mod = load_paper_modules(cfg["paper_src"] if a.paper_src is None else a.paper_src)
    install_first_play_rule(mcts_mod, cfg.get("first_play", "loss"))
    capture_roots(mcts_mod)
    torch.set_num_threads(1)
    game = chomp_mod.Chomp(cfg["rows"], cfg["cols"])
    model = resnet_mod.ResNet(game, cfg["blocks"], cfg["hidden"], torch.device("cpu"))
    it, path = last_model(a.run)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    args = {"C": cfg["C"], "num_searches": cfg["searches"],
            "dirichlet_epsilon": cfg["dir_eps"], "dirichlet_alpha": cfg["dir_alpha"]}
    mcts = mcts_mod.MCTS(game, args, model)
    rows = {k: [] for k in FIELDS}
    for g in range(a.games):
        np.random.seed(g)
        torch.manual_seed(g)
        state = game.get_initial_state()
        ply = 0
        while True:
            i = oracle.index_of_board(state)
            probs = mcts.search(state)
            action = int(np.argmax(probs))
            root = mcts_mod.Node._last_root
            win = set(oracle.winning_actions(i))
            qw = [child_q(c) for c in root.children if c.visit_count > 0 and c.action_taken in win]
            qo = [child_q(c) for c in root.children if c.visit_count > 0 and c.action_taken not in win]
            for k, v in zip(FIELDS, (g, ply, i, action, action in win, len(qw) > 0,
                                     max(qw) if qw else np.nan, max(qo) if qo else np.nan)):
                rows[k].append(v)
            state = game.get_next_state(state, action)
            _, terminal = game.get_value_and_terminated(state, action)
            if terminal:
                break
            ply += 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, iteration=it, run=str(a.run), first_play=cfg.get("first_play", "loss"), C=cfg["C"],
                        searches=cfg["searches"], **{k: np.array(v) for k, v in rows.items()})
    print(f"{a.run}: model_{it}, {a.games} games, {len(rows['ply'])} plies")


def games_of(d, grundy):
    labeled = grundy[d["pos"]] != 0
    wins = d["action_is_win"].astype(bool)
    return [(d["ply"][d["game"] == g], labeled[d["game"] == g], wins[d["game"] == g]) for g in np.unique(d["game"])]


def opening(d, n_win):
    m = d["ply"] == 0
    t = m & d["w_tried"].astype(bool)
    return {
        "games": int(m.sum()), "winning_moves_at_start": int(n_win[d["pos"][m][0]]),
        "played_move_wins": float(d["action_is_win"][m].mean()),
        "winning_move_tried": float(t.sum() / m.sum()),
        "winning_valued_below_losing": float((d["q_w_end"][t] < d["q_other_end"][t]).mean()) if t.any() else None,
        "best_value_winning_move": float(np.nanmean(d["q_w_end"][t])) if t.any() else None,
        "best_value_losing_move": float(np.nanmean(d["q_other_end"][m])),
    }


def after_first(d, grundy):
    """Match over labeled plies after ply 0, pooled."""
    lab = (grundy[d["pos"]] != 0) & (d["ply"] > 0)
    return int(lab.sum()), int((lab & d["action_is_win"].astype(bool)).sum())


def score(a):
    oracle = Oracle(a.oracle)
    res = {"definition": __doc__.split("\n\n")[0], "arms": {}}
    files = sorted(Path(a.dir).glob("*_s[0-9].npz"))
    arms = sorted({f.stem.rsplit("_s", 1)[0] for f in files})
    for arm in arms:
        pooled, per_seed, lab1, mat1 = [], {}, 0, 0
        for f in sorted(Path(a.dir).glob(f"{arm}_s[0-9].npz")):
            d = dict(np.load(f))
            g = games_of(d, oracle.grundy)
            pooled += g
            l1, m1 = after_first(d, oracle.grundy)
            lab1 += l1
            mat1 += m1
            per_seed[f.stem.rsplit("_s", 1)[1]] = {"iteration": int(d["iteration"]), "searches": int(d["searches"]),
                                                   "C": float(d["C"]), "first_play": str(d["first_play"]),
                                                   **measures(g), "opening": opening(d, oracle.n_win)}
        m = measures(pooled)
        m["match_after_first_ply"] = mat1 / lab1 if lab1 else float("nan")
        res["arms"][arm] = {"pooled": m, "per_seed": per_seed}
        print(f"{arm:11s} games {m['games']:4d}  perfect {m['perfect']:4d} ({m['perfect_share']:.3f})  "
              f"match {m['match']}/{m['labeled']} ({m['match_rate']:.3f})  after ply 0 {m['match_after_first_ply']:.3f}  "
              f"chain {m['chain_mean']:.2f}  first fail {m['first_fail_mean']:.2f}")
        for s, r in per_seed.items():
            q = r["opening"]
            print(f"   seed {s}: perfect {r['perfect']}/{r['games']}, match {r['match_rate']:.3f}; first move: played "
                  f"wins {q['played_move_wins']:.3f}, winning move tried {q['winning_move_tried']:.3f}, valued below "
                  f"a losing move in {q['winning_valued_below_losing']} of those, best value win "
                  f"{q['best_value_winning_move']} vs lose {q['best_value_losing_move']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--run", required=True)
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--out", required=True)
    p.add_argument("--oracle", default=None, help="default: the run's own config.json")
    p.add_argument("--paper-src", default=None, help="default: the run's own config.json")
    s = sub.add_parser("score")
    s.add_argument("--dir", default="results/play_traces")
    s.add_argument("--oracle", default="data/chomp_9x10.npz")
    s.add_argument("--out", default="results/play_traces.json")
    a = ap.parse_args()
    play(a) if a.cmd == "play" else score(a)


if __name__ == "__main__":
    main()
