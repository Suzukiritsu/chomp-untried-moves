"""Score a trained network on every position of the board, against the exact solution.

For each position it records the raw network (prior mass on winning moves, top-prior move, value sign) and what
the paper's MCTS does from that position with root noise switched off (epsilon = 0), so the search is
deterministic: the most-visited move after each budget in --budgets (the search with budget t is exactly the
first t simulations of a longer one, because PUCT's choice at a step does not depend on the budget), the
simulation at which a winning move is first visited (T_w), and the largest Q among the root's children visited
before it (q_at_T). Network outputs are computed once for all positions and looked up during search.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import (Oracle, _num, child_q, install_first_play_rule,  # noqa: E402
                    install_first_visit_recorder, load_paper_modules)


class TableModel:
    """Stands in for the network inside the paper's MCTS: returns the stored outputs for each board."""

    def __init__(self, oracle, logp, value):
        self.o, self.logp, self.value = oracle, logp, value
        self.device = torch.device("cpu")

    def __call__(self, x):
        x = x.numpy()
        idx = [self.o.index_of_board(b[0]) for b in x]
        return torch.from_numpy(self.logp[idx]), torch.from_numpy(self.value[idx].reshape(-1, 1))


def install_sequence_recorder(mcts_module):
    """Also keep root._seq: the root child chosen at each simulation, in order."""
    Node = mcts_module.Node
    if getattr(Node, "_seq_installed", False):
        return
    inner = Node.backpropagate

    def backpropagate(self, value):
        parent = self.parent
        if parent is not None and parent.parent is None:
            parent.__dict__.setdefault("_seq", []).append(self.action_taken)
        inner(self, value)

    Node.backpropagate = backpropagate
    Node._seq_installed = True


@torch.no_grad()
def network_table(model, game, oracle, batch=4096):
    logp = np.zeros((oracle.n, game.action_size), dtype=np.float32)
    val = np.zeros(oracle.n, dtype=np.float32)
    for lo in range(0, oracle.n, batch):
        boards = np.stack([oracle.board(i) for i in range(lo, min(lo + batch, oracle.n))])
        x = torch.tensor(game.get_encoded_state(boards), dtype=torch.float32)
        lg, v = model(x)
        logp[lo:lo + len(boards)] = torch.log_softmax(lg, dim=1).numpy()
        val[lo:lo + len(boards)] = v.numpy().reshape(-1)
    return logp, val


class Root:
    def __init__(self):
        self.root = None
        self.node = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-src", required=True)
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--budgets", default="200", help="comma list; the search runs to the largest")
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--positions", default="N", help="N = all positions with a winning move; all; or a .npy")
    ap.add_argument("--shard", default="0/1", help="i/k: evaluate every k-th position starting at i")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--first-play", choices=["loss", "parent", "draw"], default="loss")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    o = Oracle(a.oracle)
    chomp_mod, mcts_mod, resnet_mod = load_paper_modules(a.paper_src)
    install_first_visit_recorder(mcts_mod)
    install_sequence_recorder(mcts_mod)
    install_first_play_rule(mcts_mod, a.first_play)
    game = chomp_mod.Chomp(o.H, o.W)
    model = resnet_mod.ResNet(game, a.blocks, a.hidden, torch.device("cpu"))
    model.load_state_dict(torch.load(a.checkpoint, map_location="cpu"))
    model.eval()
    t0 = time.time()
    logp, val = network_table(model, game, o)
    t_net = time.time() - t0

    budgets = sorted(int(b) for b in a.budgets.split(","))
    nmax = budgets[-1]
    args = {"C": a.C, "num_searches": nmax, "dirichlet_epsilon": 0.0, "dirichlet_alpha": 0.3}
    searcher = mcts_mod.MCTSParallel(game, args, TableModel(o, logp, val))

    if a.positions == "N":
        pos = np.flatnonzero(o.grundy != 0)
    elif a.positions == "all":
        pos = np.arange(o.n)
    else:
        pos = np.load(a.positions)
    i, k = (int(t) for t in a.shard.split("/"))
    pos = pos[i::k]

    nb = len(budgets)
    rec = {
        "pos": pos.astype(np.int32),
        "top": np.zeros((len(pos), nb), np.int16), "top_is_win": np.zeros((len(pos), nb), np.int8),
        "T_w": np.full(len(pos), -1, np.int32), "q_at_T": np.full(len(pos), np.nan, np.float32),
        "w_first": np.full(len(pos), -1, np.int16), "f_at_T": np.full(len(pos), np.nan, np.float32),
        "n_w": np.zeros(len(pos), np.int32), "n_visited": np.zeros(len(pos), np.int32),
        "q_other_end": np.full(len(pos), np.nan, np.float32), "q_w_end": np.full(len(pos), np.nan, np.float32),
    }
    t1 = time.time()
    for lo in range(0, len(pos), a.batch):
        chunk = pos[lo:lo + a.batch]
        states = np.stack([o.board(p) for p in chunk])
        roots = [Root() for _ in chunk]
        searcher.search(states, roots)
        for j, (p, r) in enumerate(zip(chunk, roots)):
            row = lo + j
            win = set(o.winning_actions(p))
            seq = np.array(r.root.__dict__.get("_seq", []), dtype=np.int64)
            for b, t in enumerate(budgets):
                counts = np.bincount(seq[:t], minlength=game.action_size)
                top = int(np.argmax(counts))
                rec["top"][row, b] = top
                rec["top_is_win"][row, b] = int(top in win)
            first = r.root.__dict__.get("_first", {})
            hits = sorted(((first[x][0], first[x][1], x, first[x][2]) for x in win if x in first), key=lambda h: h[0])
            if hits:
                rec["T_w"][row] = hits[0][0]
                rec["q_at_T"][row] = np.nan if hits[0][1] is None else hits[0][1]
                rec["w_first"][row] = hits[0][2]
                rec["f_at_T"][row] = hits[0][3]
            kids = r.root.children
            rec["n_w"][row] = sum(c.visit_count for c in kids if c.action_taken in win)
            rec["n_visited"][row] = sum(1 for c in kids if c.visit_count > 0)
            qo = [child_q(c) for c in kids if c.visit_count > 0 and c.action_taken not in win]
            qw = [child_q(c) for c in kids if c.visit_count > 0 and c.action_taken in win]
            rec["q_other_end"][row] = max(qo) if qo else np.nan
            rec["q_w_end"][row] = max(qw) if qw else np.nan
    t_search = time.time() - t1
    np.savez_compressed(a.out, budgets=np.array(budgets), logp=logp, value=val,
                        first_play=np.array({"loss": 0, "parent": 1, "draw": 2}[a.first_play]), C=np.array(a.C),
                        **rec)
    print(json.dumps({"positions": int(len(pos)), "net_s": round(t_net, 1), "search_s": round(t_search, 1),
                      "share_top_win": {t: float(rec["top_is_win"][:, b].mean()) for b, t in enumerate(budgets)}}))


if __name__ == "__main__":
    main()
