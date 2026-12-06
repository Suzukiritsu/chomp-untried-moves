"""Glue between the paper's released code and our scripts.

We import the authors' Chomp game, MCTS and ResNet unchanged from their release
(https://anonymous.4open.science/r/AlphaZero-Auxiliary-Loss-F74E/, directory Chomp-Vanilla/src), and add:
- PositionIndex: board array -> index of the position in our exact solution (src/chomp_exact.py);
- a recorder hooked onto the MCTS backup step, which notes, for every child of a search root, the root's visit
  count when that child is visited for the first time and the best value among the root's children visited
  before it. The hook only reads the tree; it changes no number the search uses.
"""
import importlib
import sys
from pathlib import Path

import numpy as np


def load_paper_modules(paper_src):
    """Import chomp, mcts and resnet from the authors' Chomp-Vanilla/src directory."""
    paper_src = str(Path(paper_src).resolve())
    if paper_src not in sys.path:
        sys.path.insert(0, paper_src)
    chomp = importlib.import_module("chomp")
    mcts = importlib.import_module("mcts")
    resnet = importlib.import_module("resnet")
    return chomp, mcts, resnet


class Oracle:
    """Exact solution of H x W Chomp loaded from the .npz written by chomp_exact.py."""

    def __init__(self, path):
        d = np.load(path)
        self.H, self.W = int(d["H"]), int(d["W"])
        self.profiles = d["profiles"].astype(np.int64)
        self.size = d["size"]
        self.ptr = d["ptr"]
        self.act = d["act"].astype(np.int64)
        self.child = d["child"].astype(np.int64)
        self.grundy = d["grundy"]
        self.win = d["win"]
        self.n = len(self.grundy)
        # position index from the row-length profile, via a mixed-radix key
        self._key_base = (self.W + 1) ** np.arange(self.H)[::-1]
        keys = self.profiles @ self._key_base
        self._key_to_idx = {int(k): i for i, k in enumerate(keys)}
        self.n_moves = np.diff(self.ptr)  # legal actions, poisoned square included
        self.n_win = np.add.reduceat(self.win.astype(np.int64), self.ptr[:-1])

    def index_of_board(self, board):
        prof = (np.asarray(board) > 0.5).sum(axis=1)
        return self._key_to_idx[int(prof @ self._key_base)]

    def winning_actions(self, i):
        lo, hi = self.ptr[i], self.ptr[i + 1]
        return [int(a) for a, w in zip(self.act[lo:hi], self.win[lo:hi]) if w]

    def legal_actions(self, i):
        return [int(a) for a in self.act[self.ptr[i]:self.ptr[i + 1]]]

    def board(self, i):
        b = np.zeros((self.H, self.W))
        for r, L in enumerate(self.profiles[i]):
            b[r, :L] = 1
        return b


def _num(x):
    """value_sum is a Python number or, after a network backup in MCTSParallel, a shape-(1,) float32 array."""
    return float(np.asarray(x, dtype=np.float64).reshape(-1)[0])


def install_first_visit_recorder(mcts_module):
    """Wrap mcts.Node.backpropagate so that every search root keeps root._first = {action: (N, best_Q_before, f)}.

    N is the root's visit count at the moment the child is selected for the first time (the t-th simulation
    of a search runs at N = t, because the paper's root starts with visit count 1), and best_Q_before is the
    largest Q, in the paper's [0, 1] scale, among the root's children already visited at that moment (None if
    there is none). Q of a visited child c is 1 - (c.value_sum / c.visit_count + 1) / 2, as in Node.get_ucb. f is the
    value an untried child had at that moment (0 under the paper's rule; the parent's value under the 'parent' rule).
    """
    Node = mcts_module.Node
    if getattr(Node, "_recorder_installed", False):
        return
    original = Node.backpropagate

    def backpropagate(self, value):
        parent = self.parent
        if self.visit_count == 0 and parent is not None and parent.parent is None:
            best = None
            for c in parent.children:
                if c.visit_count > 0:
                    q = 1 - ((_num(c.value_sum) / c.visit_count) + 1) / 2
                    if best is None or q > best:
                        best = q
            rec = parent.__dict__.setdefault("_first", {})
            # value an untried move had at this moment: 0 under the paper's rule, the parent's value under 'parent'
            f = 0.0
            fp = getattr(Node, "_first_play_rule", "loss")
            if fp == "parent":
                f = (_num(parent.value_sum) / max(parent.visit_count, 1) + 1) / 2
            elif fp == "draw":
                f = 0.5
            rec[self.action_taken] = (int(parent.visit_count), best, f)
        original(self, value)

    Node.backpropagate = backpropagate
    Node._recorder_installed = True


def install_first_play_rule(mcts_module, rule):
    """rule 'loss': the paper's Node.get_ucb, an untried child counts as a loss (Q = 0), left untouched.
    rule 'draw' (a control): an untried child counts as a draw, Q = 1/2.
    rule 'parent': an untried child gets the parent's current mean value on the same [0, 1] scale,
    (V/N + 1)/2 with V, N the parent's value sum and visit count (the parent player's view), as Leela Chess Zero and
    KataGo do (they also subtract a small amount; we do not). Everything else in the score is the paper's."""
    if rule == "loss":
        return
    if rule not in ("parent", "draw"):
        raise ValueError(rule)
    import math
    Node = mcts_module.Node

    def get_ucb(self, child):
        if child.visit_count == 0:
            if rule == "draw":
                q_value = 0.5  # an untried move counts as a draw (control)
            else:
                q_value = (_num(self.value_sum) / max(self.visit_count, 1) + 1) / 2
        else:
            q_value = 1 - ((child.value_sum / child.visit_count) + 1) / 2
        return q_value + self.args['C'] * (math.sqrt(self.visit_count) / (child.visit_count + 1)) * child.prior

    Node.get_ucb = get_ucb
    Node._first_play_rule = rule


def child_q(c):
    """Q of a visited child from the parent's point of view, in the paper's [0, 1] scale."""
    return 1 - ((_num(c.value_sum) / c.visit_count) + 1) / 2


def greedy_backup(root):
    """A0GB value target (Willemsen, Baier and Kaisers 2021): from the root, follow the most-visited child
    until a node none of whose children has been visited (a leaf seen once) or a terminal node; return that
    node's value, turned to the root player's point of view. Ties go to the first child, as np.argmax."""
    node, sign = root, 1.0
    while True:
        kids = node.children
        if not kids:
            break
        counts = [c.visit_count for c in kids]
        j = int(np.argmax(counts))
        if counts[j] == 0:
            break
        node, sign = kids[j], -sign
    return sign * (_num(node.value_sum) / node.visit_count)
