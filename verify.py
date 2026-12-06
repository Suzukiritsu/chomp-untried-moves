#!/usr/bin/env python3
"""
verify.py: independent checker for the claims of PROBLEM.md, Sec. 6.

Written from PROBLEM.md alone. The only project code it uses is the authors' chomp.py, mcts.py and resnet.py in
third_party/paper/ (PROBLEM.md Sec. 1 names them as the source; claims 3, 4 and 6 run them unchanged). No project
code under src/, analysis/, scripts/ or jobs/ is imported or read; claims 3, 4 and 6 load checkpoints (by default
runs/<net>/seed_<s>/model_<i>.pt) and claim 5 loads the self-play logs in runs/ as data, and the data files, result
files and trace files are treated as data under test, never as an oracle.

  Claim 1  This checker's exact Chomp solver (integer arithmetic only) gives the facts of Sec. 2 for the 9x10 board
           and for 3x4, 9x9 and 10x11; its position order (Sec. 6) and its solution agree with every
           data/chomp_<H>x<W>.npz present. The solver is first tested against a literal solver on sets of squares
           and against four classical facts about Chomp.
  Claim 2  For every result file, each count in the summary JSON equals the count recomputed from the file's own
           records (`top`, `T_w`) and this checker's oracle (which actions are winning, which positions have exactly
           one winning action).
  Claim 3  Inequality (a') of Sec. 5, f + C*p*sqrt(T_w) >= q_at_T with f = f_at_T (f = 0 with first_play = 0, f = 1/2
           with first_play = 2, f_at_T with first_play = 1) and C as stored in the file (2 if the file has none),
           on every record with T_w >= 1 and q_at_T not NaN, decided in exact rational arithmetic. The result files
           hold no network outputs, so p, the root prior of w_first, is recomputed from the checkpoint (the authors'
           ResNet in eval mode on the CPU; softmax of the 90 logits restricted to the legal actions), once per
           checkpoint for all the files that use it. A tolerance of 1e-5 is allowed and every record within it is
           listed.
  Claim 4  A seeded random sample of records per result file is searched again with the authors' MCTSParallel and the
           file's own first-play rule (root noise off, network in eval mode on the CPU, one position per search). The
           parent-value first play of Sec. 3 and the recording of T_w, the top moves and f_at_T are added at run time
           by a subclass of their Node; their files are not changed. The recorded top moves, T_w and f_at_T are
           compared. Each mismatch is located: the search is repeated with one near-tie choice flipped, to find the
           step where the two runs part. Claim 4 passes when every mismatch is explained this way by a near-tie whose
           two best U values differ by less than 1e-4 (float rounding can break such a tie either way); the
           agreement rate is always reported.
           The first-play rules and C are those of the arm (Sec. 4: draw = rule 2, c4 = rule 0 with C = 4, vanilla800 =
           rule 0, parentq800 = rule 1; the 800 arms are scored at budgets up to 800).
  Claim 5  Every number of results/traces.json recomputed from the last self-play log of each run
           (runs/<arm>/seed_<s>/selfplay_<i>.npz, largest i) and this checker's oracle: per seed and pooled over an arm's
           seeds, perfect games, oracle-match rate, chain, first fail; the opening object. action_is_win is recomputed
           from pos and action; the logs' game structure and the consistency of the search fields are checked.
  Claim 6  Every number of results/play_traces.json recomputed from results/play_traces/<arm>_s<s>.npz, with the
           checks from the records alone (full-board start, consecutive plies, position chain, legal moves, last move
           takes (0, 0), settings of the arm, w_tried consistency); then the first --replay-games games of seed 0 of
           each arm are played again from the checkpoint with the authors' single-game MCTS.search (root noise
           0.25 / 0.3, the run's first play, C and searches, np.argmax of the visit shares, np.random.seed(g) and
           torch.manual_seed(g) before game g, one thread, CPU, eval mode) and compared ply by ply; a difference is
           reported with its arm, game and ply and does not fail the check.
  Every result file also gets consistency checks of its records against the definitions of Secs. 4 and 6.
  Long-budget files (results/eval_long/<stem>_long.npz, Sec. 6) have no summary entries; with --long DIR they get
  the consistency checks and claims 3 and 4.

The run has two passes so that its memory stays small: the first holds the 9x10 oracle and checks every file
(consistency, claim 2, claims 5 and 6 from the records) while keeping what claims 3, 4 and the replay need; the second
frees the oracle, loads torch, and takes the checkpoints one at a time.

Usage (a relative path is taken from the current directory if it exists there, else from the folder of this file):
  .venv/bin/python verify.py                 claims 1-6: claim 1, every results/eval/*.npz against
                                             results/summary.json, the traces in results/ and runs/
  .venv/bin/python verify.py --long results/eval_long      ... and the long-budget files too
  .venv/bin/python verify.py --quick         claim 1 only, on the small boards only (3x4 and the self-tests; 1 s)
  .venv/bin/python verify.py --claims 2,3    skip some claims (claim 4 re-runs searches: ~30 s per result file at
                                             budget 1600 with --sample 30)
  .venv/bin/python verify.py --runs runs --traces results/traces.json --play-traces-dir results/play_traces \\
        --play-traces results/play_traces.json --replay-games 2        the inputs of claims 5 and 6 (these are the
                                             defaults; --replay-games 0 skips the replay)
  .venv/bin/python verify.py --results results/sample --summary results/sample/summary.json \\
        --checkpoint-map '{"sample_s0_it0": "results/sample/sample_model.pt"}'
The last line printed is "ALL PASS" or "FAIL: <list of the failed checks>".
"""

import os

# At most two CPU cores: cap the BLAS / OpenMP thread pools before numpy or torch is imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    _val = os.environ.get(_var, "")
    if not _val.isdigit() or not 1 <= int(_val) <= 2:
        os.environ[_var] = "2"

import sys

sys.dont_write_bytecode = True   # a checker writes no files (no __pycache__ next to the authors' code)

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import re
import time
import zlib
from collections import Counter
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent
PAPER_DIR = REPO / "third_party" / "paper"
PAPER_MD5 = {  # PROBLEM.md Sec. 1
    "chomp.py": "78617c61d8cf92fca07593a12e0a3e29",
    "mcts.py": "5ce9a58a3ff68b577cc1f3641f0636a1",
    "resnet.py": "8b89a8f79b7834623cbe0303428ea6b8",
}

H, W = 9, 10               # the board of the experiment (Sec. 2); action a = r*W + c
A = H * W
C_PUCT = 2                 # default exploration constant C (Sec. 3; a result file may store another, Sec. 6)
NET_BLOCKS, NET_WIDTH = 4, 64
TOLERANCE = Fraction(1, 10**5)     # claim 3: allowed shortfall (stored values are rounded, the prior is recomputed)
EXPLAIN_GAP = 1e-4         # claim 4: a U-gap below this is a near-tie that float rounding can break
CANDIDATE_GAP = 1e-3       # claim 4: near-ties up to this size are tried as the place where two runs part
MAX_FLIPS = 80             # claim 4: at most this many near-ties are tried per mismatch
RULES = {0: "the paper's (an untried child has Q = 0)", 1: "parent value (an untried child has Q = (V/N + 1)/2)",
         2: "draw (an untried child has Q = 1/2)"}
PLAY_RULE_NAMES = {"loss": 0, "parent": 1, "draw": 2}      # Sec. 6, trace game format: `first_play` of play_traces
TRACE_TOL = 1e-9           # claims 5, 6: tolerance when a stored float measure is compared with the recomputed one

# Sec. 6 "File names": result file stem <arm>_s<seed>_it<i>, long-budget files <stem>_long; the checkpoint is
# runs/<net>/seed_<seed>/model_<i>.pt with net = arm, except for the two arms below.
STEM_RE = re.compile(r"^(?P<arm>.+)_s(?P<seed>\d+)_it(?P<it>\d+)$")
LONG_RE = re.compile(r"^(?P<arm>.+)_s(?P<seed>\d+)_it(?P<it>\d+)_long$")
NET_OF_ARM = {"vanillapq": "vanilla", "parentqloss": "parentq"}
# First-play rule each arm of Sec. 4 is searched with: vanillapq and parentqloss are stated in Sec. 6; the others
# follow (the paper's pipeline uses the paper's rule; parentqloss is "parentq networks searched with the paper's
# rule", so parentq itself is searched with the parent rule). Other arms (e.g. the samples) are not checked.
RULE_OF_ARM = {"vanilla": 0, "azal": 0, "a0gb": 0, "parentqloss": 0, "parentq": 1, "vanillapq": 1,
               "draw": 2, "c4": 0, "vanilla800": 0, "parentq800": 1}      # the last four: Sec. 4 controls, Sec. 6
# Exploration constant C of each arm (Sec. 4: only c4 differs from the paper's C = 2) and the number of simulations S
# of its training (Sec. 4: S = 200; the two 800 arms S = 800). Arms not listed are not checked against these.
C_OF_ARM = {a: 2.0 for a in RULE_OF_ARM}
C_OF_ARM["c4"] = 4.0
SEARCHES_OF_ARM = {a: 200 for a in RULE_OF_ARM}
SEARCHES_OF_ARM.update({"vanilla800": 800, "parentq800": 800})


# ======================================================================================================================
# Reporting and paths
# ======================================================================================================================

class Report:
    """Prints one PASS/FAIL line per check and remembers the failures for the last line."""

    def __init__(self):
        self.failures = []

    def check(self, label, ok, detail=""):
        ok = bool(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f": {detail}" if detail else ""), flush=True)
        if not ok:
            self.failures.append(label)
        return ok

    @staticmethod
    def note(text):
        print(f"        {text}", flush=True)


def section(title):
    print(f"\n== {title} ==", flush=True)


def resolve_path(p):
    """A path as given if it exists (or is absolute), else relative to the folder of this file."""
    p = Path(p).expanduser()
    if p.is_absolute() or p.exists():
        return p
    return REPO / p


def show(p):
    """A path for printing: relative to the repository when it lies inside it."""
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return str(p)


# ======================================================================================================================
# Part 1. Exact Chomp solver (integers only)
# ======================================================================================================================
#
# A position is a row-length profile s = (s_0, ..., s_{h-1}) with w >= s_0 >= ... >= s_{h-1} >= 0 and s_0 >= 1
# (Sec. 2): row r holds the squares (r, 0), ..., (r, s_r - 1). Choosing square (r, c) cuts every row r' >= r to
# length min(s_r', c). The Grundy value is the mex over all moves except the poisoned square (0, 0).

def enumerate_profiles(h, w):
    """All profiles, in the order of Sec. 6: lexicographic, s_0 = 1..w, then s_1 = 0..s_0, and so on.

    Built one coordinate at a time: the prefixes are kept in lexicographic order, and each is replaced by its
    extensions s_j = 0, 1, ..., s_{j-1} in increasing order, which keeps the whole list in lexicographic order.
    (The self-test compares this with a literal recursive enumeration.)"""
    P = np.arange(1, w + 1, dtype=np.int8)[:, None]                  # s_0 = 1..w
    for _ in range(1, h):
        counts = P[:, -1].astype(np.int64) + 1                       # s_j takes the values 0..s_{j-1}
        first = np.repeat(np.cumsum(counts) - counts, counts)        # where each prefix's block of extensions starts
        new = (np.arange(int(counts.sum())) - first).astype(np.int8)  # 0, 1, ..., s_{j-1} within each block
        P = np.hstack([np.repeat(P, counts, axis=0), new[:, None]])
    return P


def literal_profiles(h, w):
    """The same order, by recursion straight from the wording of Sec. 6 (used by the self-test only)."""
    out = []

    def extend(prefix, cap):
        if len(prefix) == h:
            out.append(prefix)
            return
        for v in range(1 if not prefix else 0, cap + 1):
            extend(prefix + (v,), v)

    extend((), w)
    return np.array(out, dtype=np.int8).reshape(-1, h)


class Board:
    """Exact solution of Chomp on an h x w board.

    profiles  (n, h)  int8   the positions, in the order of Sec. 6 (index i = row i)
    size      (n,)    int64  number of squares
    present   (n, A)  bool   square of action a is on the board, i.e. action a is legal (A = h*w)
    grundy    (n,)    int64  Grundy value
    n_win     (n,)    int64  number of winning actions (moves other than (0, 0) that lead to a P-position)
    win       (n, A)  bool   action a is winning                                                [only if tables=True]
    """

    def __init__(self, h, w, tables=False):
        self.h, self.w, self.A = h, w, h * w
        self.profiles = enumerate_profiles(h, w)
        self.n = len(self.profiles)
        actions = np.arange(self.A)
        self.act_r, self.act_c = actions // w, actions % w
        self.present = self.profiles[:, self.act_r] > self.act_c
        self.size = self.profiles.sum(axis=1).astype(np.int64)
        # Ranking table for index_of: binom[j, v] = C(h-1-j+v, h-j), exact Python integers stored as int64.
        self._binom = np.array([[math.comb(h - 1 - j + v, h - j) for v in range(w + 1)] for j in range(h)],
                               dtype=np.int64)
        self._solve(tables)

    def index_of(self, S):
        """Index (in the order of Sec. 6) of each profile in the rows of S, by a closed formula.

        The non-increasing sequences of length k with entries in 0..v number C(k+v, k). Those lexicographically
        smaller than s agree with s before some position j and have a smaller entry v < s_j there, followed by any
        tail of length k = h-1-j with entries <= v; summing C(k+v, k) over v = 0..s_j-1 gives C(k+s_j, k+1). So
        rank(s) = sum_j C(h-1-j+s_j, h-j) counts the smaller sequences including the all-zero one, which is not a
        position, and the index is rank(s) - 1. (The self-test checks this against the enumeration.)
        The sum is taken one row j at a time, so no (len(S), h) table of 64-bit integers is ever built.
        """
        rank = np.zeros(len(S), dtype=np.int64)
        for j in range(self.h):
            rank += self._binom[j][S[:, j]]
        return rank - 1

    def play(self, S, a):
        """The profiles after action a[k] in profile S[k]: rows r' >= r are cut to length min(s_r', c)."""
        r, c = self.act_r[a], self.act_c[a]
        cut = np.arange(self.h)[None, :] >= r[:, None]
        return np.where(cut, np.minimum(S, c[:, None].astype(S.dtype)), S)

    def _solve(self, tables):
        n, A_ = self.n, self.A
        self.grundy = np.full(n, -1, dtype=np.int64)
        self.n_win = np.zeros(n, dtype=np.int64)
        if tables:
            self.win = np.zeros((n, A_), dtype=bool)
        # Every move removes at least one square, so a position's children have fewer squares: solve the positions
        # in layers of equal size, smallest first. Within a layer the moves go in chunks to keep the arrays small.
        chunk = 1 << 14
        for k in range(1, A_ + 1):
            layer = np.flatnonzero(self.size == k)
            if len(layer) == 0:
                continue
            moves = self.present[layer]                        # a copy (fancy indexing)
            moves[:, 0] = False                                # (0, 0) is legal but not a move in the mex (Sec. 2)
            i, a = np.nonzero(moves)                           # i = row within the layer, a = action
            g = np.empty(len(i), dtype=np.int64)               # Grundy value of the position each move leads to
            for s in range(0, len(i), chunk):
                kids = self.index_of(self.play(self.profiles[layer[i[s:s + chunk]]], a[s:s + chunk]))
                if (kids < 0).any() or (self.grundy[kids] < 0).any():
                    raise RuntimeError("a child was not solved before its parent")
                g[s:s + chunk] = self.grundy[kids]
            seen = np.zeros((len(layer), A_ + 1), dtype=bool)  # at most A-1 options, so some value is missing
            seen[i, g] = True
            self.grundy[layer] = np.argmin(seen, axis=1)       # mex = the first value not seen
            self.n_win[layer] = np.bincount(i[g == 0], minlength=len(layer))
            if tables:
                self.win[layer[i], a] = g == 0

    def full_board(self):
        return self.n - 1                                      # (w, ..., w) comes last in lexicographic order

    def winning_actions(self, i):
        a = np.flatnonzero(self.present[i])
        a = a[a != 0]
        kids = self.index_of(self.play(np.repeat(self.profiles[i:i + 1], len(a), axis=0), a))
        return [int(x) for x in a[self.grundy[kids] == 0]]


def literal_solution(h, w):
    """Chomp solved straight from the wording of Sec. 2, independently of Board: a position is the set of its
    squares, choosing (r, c) removes every (r', c') with r' >= r and c' >= c, and g = mex over the moves other
    than (0, 0). Returns {position (frozenset of squares): Grundy value} for every position reachable from the
    full board."""
    memo = {}

    def chomp(pos, r, c):
        return frozenset(sq for sq in pos if not (sq[0] >= r and sq[1] >= c))

    def grundy(pos):
        if pos not in memo:
            options = {grundy(chomp(pos, r, c)) for (r, c) in pos if (r, c) != (0, 0)}
            v = 0
            while v in options:
                v += 1
            memo[pos] = v
        return memo[pos]

    grundy(frozenset((r, c) for r in range(h) for c in range(w)))
    return memo, chomp


def self_test(rep):
    """Test the solver before trusting it."""
    # (i) the enumeration matches the literal recursive one, and the closed-form index matches the enumeration;
    # (ii) the literal solver on sets of squares agrees on every position of every board up to 5x5.
    problems = []
    n_boards = n_positions = 0
    for h in range(1, 7):
        for w in range(1, 8):
            if not np.array_equal(enumerate_profiles(h, w), literal_profiles(h, w)):
                problems.append(f"{h}x{w}: enumeration differs from the literal recursive one")
    for h in range(1, 6):
        for w in range(1, 6):
            board = Board(h, w, tables=True)
            n_boards += 1
            if not np.array_equal(board.index_of(board.profiles), np.arange(board.n)):
                problems.append(f"{h}x{w}: index formula disagrees with the enumeration")
                continue
            memo, chomp = literal_solution(h, w)
            if len(memo) != board.n or board.n != math.comb(h + w, h) - 1:
                problems.append(f"{h}x{w}: {len(memo)} reachable positions, {board.n} profiles")
                continue
            for squares, g in memo.items():
                s = [sum(1 for (r, _) in squares if r == row) for row in range(h)]
                as_profile = frozenset((r, c) for r in range(h) for c in range(s[r]))
                if squares != as_profile or any(s[r] < s[r + 1] for r in range(h - 1)) or s[0] < 1:
                    problems.append(f"{h}x{w}: a reachable position is not of profile form")
                    break
                i = int(board.index_of(np.array([s], dtype=np.int8))[0])
                literal_win = sorted(r * w + c for (r, c) in squares
                                     if (r, c) != (0, 0) and memo[chomp(squares, r, c)] == 0)
                if board.grundy[i] != g or literal_win != [int(a) for a in np.flatnonzero(board.win[i])] \
                        or board.n_win[i] != len(literal_win):
                    problems.append(f"{h}x{w}: position {s} disagrees")
                    break
            n_positions += board.n
    rep.check("claim1 self-test: literal solver", not problems,
              f"the enumeration matches a literal recursive one on all boards up to 6x7; on all {n_boards} boards up "
              f"to 5x5 ({n_positions:,} positions) the index formula matches the enumeration, every reachable set of "
              f"squares has profile form, and Grundy values and winning actions match a solver working on sets of "
              f"squares" + (f"; problems: {problems[:5]}" if problems else ""))

    # (iii) classical facts, on larger boards.
    b = Board(1, 12)       # one row is a Nim heap: from k squares one may leave any 1..k-1 of them
    ok_row = bool((b.grundy == b.profiles[:, 0].astype(np.int64) - 1).all())
    b = Board(2, 12)       # two rows: the P-positions are exactly (k, k-1)
    p_set = {tuple(int(x) for x in s) for s in b.profiles[b.grundy == 0]}
    ok_two = p_set == {(k, k - 1) for k in range(1, 13)}
    square_boards = [Board(n, n) for n in range(2, 9)]   # n x n: taking (1, 1) leaves two equal arms; then mirror
    ok_square = all((sq.w + 1) in sq.winning_actions(sq.full_board()) for sq in square_boards)
    ok_steal = all(Board(h, w).grundy[-1] > 0 for h in range(1, 8) for w in range(1, 8) if (h, w) != (1, 1))
    rep.check("claim1 self-test: classical facts", ok_row and ok_two and ok_square and ok_steal,
              f"1xw rows have g = k-1 (w <= 12): {ok_row}; 2xw P-positions are exactly (k, k-1) (w <= 12): "
              f"{ok_two}; on nxn (n = 2..8) taking (1, 1) wins: {ok_square}; every rectangle up to 7x7 except 1x1 "
              f"is an N-position (strategy stealing): {ok_steal}")


def check_data_file(rep, board):
    """Compare data/chomp_<h>x<w>.npz (data under test) with this checker's solution, position by position."""
    path = REPO / "data" / f"chomp_{board.h}x{board.w}.npz"
    tag = f"claim1 data/chomp_{board.h}x{board.w}.npz"
    if not path.exists():
        Report.note(f"{show(path)} is not present; not checked")
        return
    z = np.load(path, allow_pickle=False)
    missing = [k for k in ("profiles", "grundy", "ptr", "act", "child", "win") if k not in z.files]
    if missing:
        rep.check(f"{tag} arrays", False, f"missing arrays {missing}")
        return
    n, A_ = board.n, board.A
    dims_ok = all(int(z[k]) == v for k, v in (("H", board.h), ("W", board.w)) if k in z.files)
    prof = z["profiles"]
    prof_ok = prof.shape == board.profiles.shape and np.array_equal(prof.astype(np.int64),
                                                                    board.profiles.astype(np.int64))
    size_ok = "size" not in z.files or np.array_equal(z["size"].astype(np.int64), board.size)
    rep.check(f"{tag} position order", dims_ok and prof_ok and size_ok,
              f"{len(prof):,} profiles stored, {n:,} expected, same order as Sec. 6: {prof_ok}"
              + ("" if dims_ok else "; H, W differ") + ("" if size_ok else "; sizes differ"))
    grundy = z["grundy"]
    g_ok = grundy.shape == (n,) and np.array_equal(grundy.astype(np.int64), board.grundy)
    n_bad = int((grundy.astype(np.int64) != board.grundy).sum()) if grundy.shape == (n,) else n
    rep.check(f"{tag} grundy", g_ok, f"{n:,} values, {n_bad:,} differ")

    # Action lists (CSR): position i lists its legal actions act[ptr[i]:ptr[i+1]], each with its child index
    # (-1 for the poisoned square) and a winning flag. Every square is a legal action, so position i must list
    # exactly size[i] actions, all legal and distinct: then they are all of its legal actions.
    ptr = z["ptr"].astype(np.int64)
    act = z["act"].astype(np.int32)                            # int32 throughout: the 10x11 lists have 19M entries
    child = z["child"].astype(np.int32)
    win = z["win"].astype(bool)
    shape_ok = (ptr.shape == (n + 1,) and ptr[0] == 0 and ptr[-1] == len(act) == len(child) == len(win)
                and (np.diff(ptr) == board.size).all())
    if not rep.check(f"{tag} action lists: lengths", shape_ok,
                     f"{len(act):,} entries; each position lists as many actions as it has squares"):
        return
    owner = np.repeat(np.arange(n, dtype=np.int32), np.diff(ptr))
    if not rep.check(f"{tag} action lists: action range", ((act >= 0) & (act < A_)).all(),
                     f"actions in 0..{A_ - 1}"):
        return
    legal = board.present[owner, act]
    listed = np.zeros(n * A_, dtype=bool)                      # one flag per (position, action) pair
    listed[owner.astype(np.int64) * A_ + act] = True
    distinct = int(listed.sum()) == len(act)
    del listed
    if not rep.check(f"{tag} action lists: legal actions", legal.all() and distinct,
                     f"{int((~legal).sum()):,} illegal entries, all distinct within a position: {distinct}"):
        return
    mine = np.empty(len(act), dtype=np.int32)
    chunk = 1 << 18
    for s in range(0, len(act), chunk):
        mine[s:s + chunk] = board.index_of(board.play(board.profiles[owner[s:s + chunk]], act[s:s + chunk]))
    mine[act == 0] = -1
    my_win = (act != 0) & (board.grundy[np.maximum(mine, 0)] == 0)
    n_child = int((mine != child).sum())
    n_win = int((my_win != win).sum())
    rep.check(f"{tag} action lists: child and win", n_child == 0 and n_win == 0,
              f"{n_child:,} child indices and {n_win:,} winning flags differ from this solver")
    increasing = ((np.diff(act) > 0) | (owner[1:] != owner[:-1])).all()
    if not increasing:
        Report.note("the stored action lists are not all in increasing action order (they were compared as sets)")


def claim1(rep, quick):
    section("Claim 1: the facts of PROBLEM.md Sec. 2, from this checker's exact solver")
    t0 = time.time()
    self_test(rep)

    b = Board(3, 4, tables=True)
    rep.check("claim1 3x4 positions and P-positions", b.n == 34 and int((b.grundy == 0).sum()) == 7,
              f"{b.n} positions (stated 34), {int((b.grundy == 0).sum())} P-positions (stated 7)")
    check_data_file(rep, b)
    if quick:
        Report.note(f"--quick: the 9x9, 9x10 and 10x11 boards are not checked ({time.time() - t0:.1f} s)")
        return None

    b = Board(9, 10, tables=True)
    full = b.full_board()
    rep.check("claim1 9x10 positions", b.n == 92377 == math.comb(19, 9) - 1,
              f"{b.n:,} positions enumerated; C(19, 9) - 1 = {math.comb(19, 9) - 1:,}; stated 92,377")
    n_p = int((b.grundy == 0).sum())
    rep.check("claim1 9x10 P- and N-positions", (n_p, b.n - n_p) == (1739, 90638),
              f"{n_p:,} P-positions, {b.n - n_p:,} N-positions (stated 1,739 and 90,638)")
    is_n = b.grundy > 0
    exact = Counter(int(x) for x in b.n_win[is_n])
    capped = Counter(min(w, 6) for w in exact.elements())
    stated = {1: 40147, 2: 39100, 3: 10511, 4: 815, 5: 63, 6: 2}
    rep.check("claim1 9x10 N-positions by number of winning actions", dict(capped) == stated,
              "w = " + ", ".join(f"{w}: {exact[w]:,}" for w in sorted(exact))
              + " (stated 1: 40,147, 2: 39,100, 3: 10,511, 4: 815, 5: 63, >=6: 2)")
    rep.check("claim1 9x10 every N-position has a winning action, no P-position has one",
              (b.n_win[is_n] >= 1).all() and (b.n_win[~is_n] == 0).all())
    wa = b.winning_actions(full)
    rep.check("claim1 9x10 full board", b.grundy[full] == 15 and wa == [67, 84],
              f"g = {b.grundy[full]}, winning actions {wa} (stated g = 15, {{67, 84}})")
    check_data_file(rep, b)
    board_9x10 = b

    b = Board(9, 9)
    wa = b.winning_actions(b.full_board())
    rep.check("claim1 9x9 full board", b.grundy[-1] == 20 and wa == [10],
              f"{b.n:,} positions, full board g = {b.grundy[-1]}, winning actions {wa} (stated g = 20, {{10}})")
    check_data_file(rep, b)

    b = Board(10, 11)
    wa = b.winning_actions(b.full_board())
    rep.check("claim1 10x11 full board", b.grundy[-1] == 68 and wa == [24],
              f"{b.n:,} positions, full board g = {b.grundy[-1]}, winning actions {wa} with a = 11r + c "
              f"(stated g = 68, {{24}})")
    check_data_file(rep, b)
    del b
    Report.note(f"claim 1 took {time.time() - t0:.1f} s")
    return board_9x10


# ======================================================================================================================
# Part 2. Result files, first pass: consistency and claim 2 (with the oracle), and what claims 3 and 4 will need
# ======================================================================================================================

# Fields of the result format (Sec. 6) that the checks use; n_visited, q_other_end, q_w_end are not defined there.
RESULT_FIELDS = ("budgets", "pos", "top", "top_is_win", "T_w", "q_at_T", "w_first", "f_at_T", "first_play", "n_w")
# `C` is optional: a file without it used C = 2 (Sec. 6)
COUNT_KEYS = ("n_positions", "budgets", "top_win", "visited", "n_w1", "top_win_w1", "visited_w1")


def top_is_winning(R, b):
    """(records, budgets) bool: the recorded top move is a winning action at the record's position (oracle)."""
    pos, top = R["pos"].astype(np.int64), R["top"].astype(np.int64)
    top_ok = (top >= 0) & (top < b.A)
    return top_ok & b.win[pos][np.arange(len(pos))[:, None], np.clip(top, 0, b.A - 1)]


def consistency(rep, stem, R, b, arm, first_play, long, C=2.0, C_stored=True):
    """Check the records against the definitions of Secs. 4 and 6 (no counts; a count could hide a bad record).
    Returns False when the arrays do not have the shapes of the format, so nothing else can be checked."""
    tag = f"{stem} consistency"
    pos = R["pos"].astype(np.int64)
    budgets = [int(t) for t in R["budgets"]]
    top = R["top"].astype(np.int64)
    T_w = R["T_w"].astype(np.int64)
    m = len(pos)
    shapes_ok = (len(budgets) > 0 and budgets == sorted(budgets) and top.shape == (m, len(budgets))
                 and R["top_is_win"].shape == top.shape
                 and all(R[k].shape == (m,) for k in ("T_w", "q_at_T", "w_first", "f_at_T", "n_w"))
                 and ((pos >= 0) & (pos < b.n)).all())
    if not rep.check(f"{tag}: record shapes", shapes_ok, f"{m:,} records, budgets {budgets}"):
        return False

    rows = np.arange(m)[:, None]
    top_c = np.clip(top, 0, b.A - 1)
    legal_top = (top >= 0) & (top < b.A) & b.present[pos][rows, top_c]
    rep.check(f"{tag}: top moves are legal", legal_top.all(),
              f"{int((~legal_top).sum())} top moves are not legal actions at their position")
    top_win = top_is_winning(R, b)
    n_tiw = int((R["top_is_win"].astype(bool) != top_win).sum())
    rep.check(f"{tag}: top_is_win agrees with the oracle", n_tiw == 0, f"{n_tiw} entries differ")
    maxb = max(budgets)
    bad_T = int((~((T_w == -1) | ((T_w >= 1) & (T_w <= maxb)))).sum())
    implied = sum(int((top_win[:, j] & ~((T_w >= 1) & (T_w <= t))).sum()) for j, t in enumerate(budgets))
    rep.check(f"{tag}: T_w", bad_T == 0 and implied == 0,
              f"{bad_T} records with T_w outside {{-1}} or 1..{maxb}; {implied} cases of a winning top move at a "
              f"budget t with T_w not in 1..t (impossible: the top move was chosen at some simulation <= t)")
    w_first = R["w_first"].astype(np.int64)
    n_w = R["n_w"].astype(np.int64)
    found = T_w >= 1
    wf_win = (w_first >= 0) & (w_first < b.A) & b.win[pos, np.clip(w_first, 0, b.A - 1)]
    bad_wf = int((found & ~wf_win).sum()) + int((~found & (w_first != -1)).sum())
    bad_nw = int((found != (n_w >= 1)).sum())
    rep.check(f"{tag}: w_first and n_w", bad_wf == 0 and bad_nw == 0,
              f"{bad_wf} records where w_first is not (-1 if T_w = -1, else a winning action); {bad_nw} where "
              f"n_w >= 1 does not match T_w >= 1")
    # Simulation 1 visits some child, so before any simulation T >= 2 a visited child exists: q_at_T is NaN exactly
    # when T_w is -1 or 1; and Q lies in [0, 1] (Sec. 3).
    q_at_T = R["q_at_T"].astype(np.float64)
    bad_nan = int((np.isnan(q_at_T) != ((T_w == -1) | (T_w == 1))).sum())
    bad_range = int(((q_at_T < 0) | (q_at_T > 1)).sum())          # NaN compares False
    rep.check(f"{tag}: q_at_T", bad_nan == 0 and bad_range == 0,
              f"{bad_nan} records where q_at_T is NaN but T_w >= 2, or not NaN but T_w is -1 or 1; "
              f"{bad_range} values outside [0, 1]")
    # f_at_T (Sec. 6): NaN iff T_w = -1; 0 under the paper's rule; under the parent rule (V/N + 1)/2 lies in [0, 1],
    # and equals 1/2 when T_w = 1 (a search root starts with N = 1 and V = 0, Sec. 3).
    f = R["f_at_T"].astype(np.float64)
    bad_nan = int((np.isnan(f) == found).sum())
    if first_play == 0:
        bad_val, rule = int((found & (f != 0)).sum()), "0 (paper's rule)"
    elif first_play == 2:
        bad_val, rule = int((found & (f != 0.5)).sum()), "1/2 (draw first play)"
    else:
        bad_val = int((found & ~((f >= 0) & (f <= 1))).sum()) + int((found & (T_w == 1) & (f != 0.5)).sum())
        rule = "in [0, 1], and 1/2 when T_w = 1 (parent rule)"
    rep.check(f"{tag}: f_at_T", bad_nan == 0 and bad_val == 0,
              f"{bad_nan} records where f_at_T is NaN but T_w >= 1, or not NaN but T_w = -1; "
              f"{bad_val} values with T_w >= 1 that are not {rule}")
    if arm in RULE_OF_ARM:
        rep.check(f"{tag}: first_play matches the arm", first_play == RULE_OF_ARM[arm],
                  f"arm {arm} is searched with first_play = {RULE_OF_ARM[arm]} (Secs. 4, 6); the file has {first_play}")
        rep.check(f"{tag}: C matches the arm", math.isfinite(C) and C == C_OF_ARM[arm],
                  f"arm {arm} is searched with C = {C_OF_ARM[arm]:g} (Sec. 4); the file "
                  + (f"has C = {C:g}" if C_stored else "has no C, so C = 2"))
    else:
        rep.check(f"{tag}: C is positive and finite", math.isfinite(C) and C > 0, f"C = {C:g}")
        Report.note(f"arm '{arm}' is not an arm of Sec. 4, so the first-play rule is taken from the file alone")
    at_p = int((b.grundy[pos] == 0).sum())
    rep.check(f"{tag}: records are at N-positions", at_p == 0,
              f"{at_p} records at P-positions (Sec. 4 scores N-positions)")
    if long:
        listed = REPO / "data" / "sample_w1_5000.npy"
        if listed.exists():
            sample = np.load(listed, allow_pickle=False).astype(np.int64)
            same = len(sample) == m and np.array_equal(np.sort(pos), np.sort(sample))
            rep.check(f"{tag}: positions are those of data/sample_w1_5000.npy", same,
                      f"{m:,} records, {len(sample):,} listed positions"
                      + ("; same positions, in another order" if same and not np.array_equal(pos, sample) else ""))
        else:
            rep.check(f"{tag}: positions are those of data/sample_w1_5000.npy", False, "that file is not present")
        Report.note(f"{int((b.n_win[pos] == 1).sum()):,} of the {m:,} positions have exactly one winning action")
    covered = np.unique(pos)
    Report.note(f"records cover {covered.size:,} distinct positions of the {int((b.grundy > 0).sum()):,} "
                f"N-positions; {m - covered.size} duplicates")
    return True


def same_json(a, b):
    """Exact equality of JSON values that should be integers or lists of integers (floats are not accepted)."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_json(x, y) for x, y in zip(a, b))
    return type(a) is int and type(b) is int and a == b


def claim2(rep, stem, R, entry, b):
    """Recompute every count of the summary entry from the records `top`, `T_w` and this checker's oracle."""
    tag = f"claim2 {stem}"
    pos = R["pos"].astype(np.int64)
    budgets = [int(t) for t in R["budgets"]]
    T_w = R["T_w"].astype(np.int64)
    top_win = top_is_winning(R, b)                              # (records, budgets): top move is winning (oracle)
    hit = [(T_w >= 1) & (T_w <= t) for t in budgets]            # a winning action chosen within t simulations
    w1 = b.n_win[pos] == 1                                      # N-position with exactly one winning action
    mine = {
        "n_positions": len(pos),
        "budgets": budgets,
        "top_win": [int(x) for x in top_win.sum(axis=0)],
        "visited": [int(h.sum()) for h in hit],
        "n_w1": int(w1.sum()),
        "top_win_w1": [int(x) for x in top_win[w1].sum(axis=0)],
        "visited_w1": [int((h & w1).sum()) for h in hit],
    }
    if entry is None:
        rep.check(f"{tag} summary entry", False, "the summary has no entry for this file")
        return
    for key in COUNT_KEYS:
        theirs = entry.get(key)
        rep.check(f"{tag} {key}", same_json(theirs, mine[key]), f"summary {theirs}, recomputed {mine[key]}")
    extra = sorted(set(entry) - set(COUNT_KEYS))
    if extra:
        Report.note(f"summary keys not covered by claim 2 (not checked): {extra}")


class FileJob:
    """What claims 3 and 4 need from one result file, taken in the first pass while the 9x10 oracle is in memory:
    for claim 3 the eligible records (T_w >= 1, q_at_T not NaN) and whether their w_first is winning; for claim 4
    the sampled records with their positions' profiles and winning actions. The second pass needs only these and
    the profiles of the positions (to build the network's input)."""

    def __init__(self, stem, R, b, first_play, checkpoint, claims, n_sample, seed, C=2.0):
        self.stem, self.first_play, self.checkpoint, self.seed, self.C = stem, first_play, checkpoint, seed, C
        self.budgets = [int(t) for t in R["budgets"]]
        pos = R["pos"].astype(np.int64)
        self.n_records = len(pos)
        self.c3 = self.c4 = None
        if 3 in claims:
            T_w = R["T_w"].astype(np.int64)
            idx = np.flatnonzero((T_w >= 1) & ~np.isnan(R["q_at_T"]))
            P, w = pos[idx], R["w_first"][idx].astype(np.int64)
            self.c3 = {"idx": idx.astype(np.int32), "pos": P.astype(np.int32), "w": w.astype(np.int16),
                       "T": T_w[idx].astype(np.int32), "q": R["q_at_T"][idx].copy(),
                       "f": (np.zeros(len(idx), dtype=np.float32) if first_play == 0 else
                         np.full(len(idx), 0.5, dtype=np.float32) if first_play == 2 else R["f_at_T"][idx].copy()),
                       "w_ok": (w >= 0) & (w < b.A) & b.win[P, np.clip(w, 0, b.A - 1)]}
        if 4 in claims and n_sample > 0:
            rng = np.random.default_rng([seed, zlib.crc32(stem.encode())])
            sample = np.sort(rng.choice(len(pos), size=min(n_sample, len(pos)), replace=False))
            sp = pos[sample]
            self.c4 = {"sample": sample, "pos": sp, "profiles": b.profiles[sp].copy(), "win": b.win[sp].copy(),
                       "rec": {k: R[k][sample].copy() for k in ("top", "T_w", "w_first", "q_at_T", "f_at_T", "n_w")}}


# ======================================================================================================================
# Part 3. Second pass: the authors' code, the network table, claim 3 and claim 4
# ======================================================================================================================

def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def states_of(profiles):
    """Board arrays in the authors' representation (Chomp.get_initial_state: 1.0 = square present), one per profile."""
    return (np.arange(W)[None, None, :] < profiles.astype(np.int64)[:, :, None]).astype(np.float64)


class Trace:
    """State of the search being run (one at a time): its log, the first-play rule, and where the current
    simulation is (set at the root's select, advanced at each deeper select). Kept here, not on the nodes, so the
    traced nodes are no larger than the authors' (a search tree holds tens of thousands of them)."""
    log = None
    depth = 0
    first_play = 0
    ucbs = None
    root = None             # the root of the last single-game search (set by PlainNode; claim 6 replay)


def parent_value(node):
    """Parent-value first play (Sec. 3): an untried child of `node` gets Q = (V/N + 1)/2, with V and N the node's own
    value sum and visit count (its player's view), computed with the same operations as the authors' Q."""
    return ((node.value_sum / node.visit_count) + 1) / 2


def as_float(x):
    return np.asarray(x, dtype=np.float64).item()


def free_tree(root):
    """Break the parent <-> child links of a finished search tree, so that it is freed at once (without waiting
    for the cycle collector) and memory does not build up from one search to the next."""
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        node.children = []
        node.parent = None


class Diverged(Exception):
    """Raised from the tracing hooks to end a trial search as soon as it visibly departs from a record."""


class SearchLog:
    """What one traced search records, with the definitions of Secs. 4 and 6.

    top[t]            most-visited root action after t simulations (lowest action index on ties), t in budgets
    T_w, w_first      first simulation that chooses a winning action at the root, and that action (-1 if none)
    q_at_T            max Q over root children visited before simulation T_w, at the start of it (NaN if none)
    f_at_T            the value an untried root child has at the start of simulation T_w (0 under the paper's rule)
    n_w               visits to winning actions after the longest budget
    near              (simulation, depth, U-gap) of every choice whose best and second-best U differ by < CANDIDATE_GAP
    force             (simulation, depth) at which the second-best child is taken instead (to test a parting point)
    target            (recorded tops by budget, recorded T_w): if given, the search stops (Diverged) at the first
                      visible difference from them
    """

    def __init__(self, win_row, budgets, first_play, force=None, target=None):
        self.win_row = win_row
        self.budgets = set(int(t) for t in budgets)
        self.max_budget = max(self.budgets)
        self.first_play = first_play
        self.force = force
        self.target = target
        self.forced = False
        self.diverged = False
        self.sim = 0
        self.top = {}
        self.T_w, self.w_first = -1, -1
        self.q_at_T = self.f_at_T = float("nan")
        self.n_w = 0
        self.near = []
        self.root_gap = {}

    @staticmethod
    def q_of(child):
        # Q exactly as the authors' get_ucb computes it for a visited child (float32 arithmetic on their arrays).
        return as_float(1 - ((child.value_sum / child.visit_count) + 1) / 2)

    def after_select(self, node, chosen, ucbs, depth):
        """Called after the authors' select() at `node`; `ucbs` are the U values it compared, in child order."""
        k = next(j for j, ch in enumerate(node.children) if ch is chosen)
        second = None
        if len(ucbs) > 1:
            second = max((j for j in range(len(ucbs)) if j != k), key=lambda j: ucbs[j])   # first one on ties
            gap = ucbs[k] - ucbs[second]
            if depth == 0:
                self.root_gap[self.sim] = gap
            if gap < CANDIDATE_GAP:
                self.near.append((self.sim, depth, gap))
        if self.force == (self.sim, depth) and second is not None:
            chosen, self.forced = node.children[second], True
        if depth == 0 and self.T_w < 0 and self.win_row[chosen.action_taken]:
            self.T_w, self.w_first = self.sim, int(chosen.action_taken)
            visited = [self.q_of(ch) for ch in node.children if ch.visit_count > 0]
            self.q_at_T = max(visited) if visited else float("nan")
            self.f_at_T = (as_float(parent_value(node)) if self.first_play == 1
                           else 0.5 if self.first_play == 2 else 0.0)
        if depth == 0 and self.target is not None:
            rec_T = self.target[1]
            if (self.T_w >= 1 and self.T_w != rec_T) or (1 <= rec_T <= self.sim and self.T_w < 0):
                raise Diverged
        return chosen

    def after_simulation(self, root):
        """Called when a simulation has been backed up to the root."""
        t = root.visit_count - 1                                    # the root starts with N = 1
        if t in self.budgets:
            visits = np.zeros(len(self.win_row), dtype=np.int64)
            for ch in root.children:
                visits[ch.action_taken] = ch.visit_count
            self.top[t] = int(np.argmax(visits))                    # argmax returns the lowest index on ties
            if t == self.max_budget:
                self.n_w = int(visits[self.win_row].sum())
            if self.target is not None and self.top[t] != self.target[0][t]:
                raise Diverged


class SearchSlot:
    """Stands in for the authors' self-play game object, which MCTSParallel.search uses only through .root and
    .node. When their search sets .root, the new root node gets this slot's log."""

    def __init__(self, log):
        self.log, self.node, self._root = log, None, None

    @property
    def root(self):
        return self._root

    @root.setter
    def root(self, node):
        node.log = self.log
        self._root = node


class Paper:
    """The authors' chomp.py, mcts.py and resnet.py, loaded by path and unchanged. Tracing and the parent-value
    first play are added at run time by rebinding the name `Node` in their mcts module to a subclass, so that their
    MCTSParallel.search and Node.expand create traced nodes; every other search decision is made by their code."""

    def __init__(self):
        self.chomp = load_module("paper_chomp", PAPER_DIR / "chomp.py")
        self.mcts = load_module("paper_mcts", PAPER_DIR / "mcts.py")
        self.resnet = load_module("paper_resnet", PAPER_DIR / "resnet.py")
        self.game = self.chomp.Chomp(H, W)
        authors_node = self.mcts.Node

        class TracedNode(authors_node):
            log = None                                      # set on roots only, by SearchSlot

            def get_ucb(self, child):
                u = super().get_ucb(child)                  # the authors' U, in which an untried child has Q = 0
                if child.visit_count == 0:
                    if Trace.first_play == 1:
                        u = u + parent_value(self)          # Q = (V/N + 1)/2 instead of 0 (Sec. 3)
                    elif Trace.first_play == 2:
                        u = u + 0.5                         # Q = 1/2 instead of 0 (Sec. 3, draw first play)
                if Trace.ucbs is not None:
                    Trace.ucbs.append(u)
                return u

            def select(self):
                if self.parent is None:                     # a simulation starts at the root
                    Trace.log, Trace.depth = self.log, 0
                    if self.log is not None:
                        self.log.sim = self.visit_count     # N = t during simulation t
                else:
                    Trace.depth += 1
                Trace.ucbs = []
                chosen = super().select()                   # the authors' rule: first child with the largest U
                ucbs = [as_float(u) for u in Trace.ucbs]
                Trace.ucbs = None
                if Trace.log is None or chosen is None:
                    return chosen
                return Trace.log.after_select(self, chosen, ucbs, Trace.depth)

            def backpropagate(self, value):
                super().backpropagate(value)                # updates this node, then its ancestors (recursively)
                if self.parent is None and self.log is not None:
                    self.log.after_simulation(self)

        class PlainNode(authors_node):
            """The authors' node with only the first-play rules of Sec. 3 added, for the claim-6 replay of whole
            games with the authors' single-game MCTS.search. Remembers the root of the search that was last run."""

            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                if self.parent is None:
                    Trace.root = self

            def get_ucb(self, child):
                u = super().get_ucb(child)
                if child.visit_count == 0:
                    if Trace.first_play == 1:
                        u = u + parent_value(self)
                    elif Trace.first_play == 2:
                        u = u + 0.5
                return u

        self.nodes = {"traced": TracedNode, "plain": PlainNode}
        self.use("traced")

    def use(self, kind):
        """Make the authors' search create nodes of this kind (rebinding the name `Node` in their mcts module)."""
        self.mcts.Node = self.nodes[kind]

    def load_network(self, checkpoint, threads=2):
        import torch
        torch.set_num_threads(threads)
        model = self.resnet.ResNet(self.game, NET_BLOCKS, NET_WIDTH, torch.device("cpu"))
        obj = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
            obj = obj["state_dict"]
        model.load_state_dict(obj)
        model.eval()
        return model

    def logits(self, model, states):
        """The network's 90 policy logits for a batch of boards (eval mode, the authors' input encoding)."""
        import torch
        with torch.no_grad():
            policy, _ = model(torch.tensor(self.game.get_encoded_state(states)))
        return policy.numpy()

    def search(self, model, profile, budgets, win_row, first_play, force=None, target=None, C=C_PUCT):
        """One position, searched alone with the authors' MCTSParallel and the given first-play rule: root noise
        off (epsilon = 0), budget = the longest stored budget; the tops at the shorter budgets are read off on the
        way (Sec. 4)."""
        state = states_of(profile[None, :])
        args = {"C": C, "num_searches": int(max(budgets)), "dirichlet_epsilon": 0.0, "dirichlet_alpha": 0.3}
        log = SearchLog(win_row, budgets, first_play, force, target)
        slot = SearchSlot(log)
        Trace.first_play = first_play
        try:
            self.mcts.MCTSParallel(self.game, args, model).search(state, [slot])
        except Diverged:
            log.diverged = True
        finally:
            Trace.log, Trace.first_play, Trace.ucbs = None, 0, None
            if slot.root is not None:
                free_tree(slot.root)
        return log


class NetworkTable:
    """The network's policy logits at a set of positions, computed once per checkpoint (in batches, eval mode, CPU)
    and shared by every result file that uses the checkpoint."""

    def __init__(self, paper, model, positions, profiles, batch=64):     # small batches keep the activations small
        self.positions = np.unique(np.asarray(positions, dtype=np.int64))
        self.logits = np.empty((len(self.positions), A), dtype=np.float32)
        for s in range(0, len(self.positions), batch):
            self.logits[s:s + batch] = paper.logits(model, states_of(profiles[self.positions[s:s + batch]]))

    def prior(self, pos, actions, legal):
        """P(a | s) = softmax of the logits restricted to the legal actions (Sec. 4), in float64."""
        logits = self.logits[np.searchsorted(self.positions, pos)].astype(np.float64)
        logits = np.where(legal, logits, -np.inf)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))       # illegal actions: exp(-inf) = 0
        return (e / e.sum(axis=1, keepdims=True))[np.arange(len(pos)), actions]


def claim3(rep, job, table, profiles):
    """Inequality (a'): f + C * p * sqrt(T_w) >= q_at_T on every record with T_w >= 1 and q_at_T not NaN, where
    f = f_at_T (f = 0 in files with first_play = 0) and p is the root prior of w_first from the checkpoint."""
    tag = f"claim3 {job.stem}"
    c3 = job.c3
    k = len(c3["idx"])
    if k == 0:
        rep.check(f"{tag} inequality (a')", True, "no eligible records (T_w >= 1 and q_at_T not NaN)")
        return
    rep.check(f"{tag} w_first is a winning action", c3["w_ok"].all(),
              f"{int((~c3['w_ok']).sum())} of {k:,} eligible records have a w_first that is not winning")
    P = c3["pos"].astype(np.int64)
    w = np.clip(c3["w"].astype(np.int64), 0, A - 1)
    T = c3["T"].astype(np.int64)
    q = c3["q"].astype(np.float64)                             # float32 -> float64 is exact
    f = c3["f"].astype(np.float64)

    # p in float64 from the network's float32 logits; the logs cannot be exponentiated exactly, so the float64
    # result is then taken as an exact rational, like the stored values.
    p = np.empty(k)
    act_r, act_c = np.arange(A) // W, np.arange(A) % W
    for s in range(0, k, 8192):
        sl = slice(s, s + 8192)
        legal = profiles[P[sl]][:, act_r] > act_c
        p[sl] = table.prior(P[sl], w[sl], legal)

    # Exact decision. With d = q - f, the inequality is C*p*sqrt(T) >= d. It holds when d <= 0 (the left side is
    # >= 0); when d > 0 both sides are >= 0, so it is (C*p)^2 * T >= d^2. The same with d - 1e-5 is the tolerant test.
    getcontext().prec = 50
    c = Fraction(job.C)
    below = []            # (record, slack) of records with f + C*p*sqrt(T) < q exactly
    below_tol = no_f = 0
    for j, (p_j, q_j, f_j, t_j) in enumerate(zip(p.tolist(), q.tolist(), f.tolist(), T.tolist())):
        if math.isnan(f_j):
            no_f += 1                                          # f_at_T missing: (a') cannot be evaluated
            continue
        d = Fraction(q_j) - Fraction(f_j)                     # the exact values of the floats
        lhs_sq = (c * Fraction(p_j)) ** 2 * t_j
        if d > 0 and lhs_sq < d * d:
            p_x = Fraction(p_j)
            slack = (Decimal(Fraction(job.C).numerator) / Decimal(Fraction(job.C).denominator) * Decimal(p_x.numerator) / Decimal(p_x.denominator) * Decimal(t_j).sqrt()
                     - Decimal(d.numerator) / Decimal(d.denominator))
            below.append((j, float(slack)))
            d_tol = d - TOLERANCE
            if d_tol > 0 and lhs_sq < d_tol * d_tol:
                below_tol += 1

    # Smallest slack f + C*p*sqrt(T) - q over all eligible records (float64; the exact sign is decided above).
    slack_f = np.where(np.isnan(f), np.inf, f + job.C * p * np.sqrt(T) - q)
    jm = int(np.argmin(slack_f))
    rule = {0: "f = 0, paper", 1: "f = f_at_T, parent", 2: "f = 1/2, draw"}[job.first_play] + f", C = {job.C:g}"
    rep.check(f"{tag} inequality (a')", below_tol == 0 and no_f == 0,
              f"{k:,} eligible records ({rule} rule); {len(below)} with f + C*p*sqrt(T_w) < q_at_T exactly, "
              f"{len(below) - below_tol} of them within the 1e-5 tolerance and {below_tol} beyond it"
              + (f", {no_f} without f_at_T" if no_f else "")
              + f"; minimum slack {float(slack_f[jm]):.3e} at record {int(c3['idx'][jm])} (position {int(P[jm])}, "
                f"T_w = {int(T[jm])}, p = {float(p[jm]):.6g}, f = {float(f[jm]):.6g}, q_at_T = {float(q[jm]):.6g})")
    for j, slack in below[:10]:
        Report.note(f"below 0: record {int(c3['idx'][j])} (position {int(P[j])}, T_w = {int(T[j])}, p = {p[j]:.8g}, "
                    f"f = {f[j]:.8g}, q_at_T = {q[j]:.8g}): slack {slack:.3e}"
                    + ("" if slack >= -1e-5 else "  <- beyond the tolerance"))
    if len(below) > 10:
        Report.note(f"... and {len(below) - 10} more records below 0")


def first_difference(budgets, rec_top, rec_T, log):
    """The first simulation after which the recorded run and the re-run visibly differ (None if they agree)."""
    times = []
    for t, r in zip(budgets, rec_top):
        if log.top[t] != r:
            times.append(t)
            break
    if rec_T != log.T_w:
        times.append(min(x for x in (rec_T, log.T_w) if x >= 1))
    return min(times) if times else None


def same_float(a, b, tol=1e-6):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol


def claim4(rep, job, paper, model):
    stem, first_play, budgets, c4 = job.stem, job.first_play, job.budgets, job.c4
    rec = c4["rec"]
    tag = f"claim4 {stem}"
    k = len(c4["sample"])
    if k == 0:
        rep.check(f"{tag} recorded top moves and T_w reproduced", False, "the file has no records to re-search")
        return
    t0 = time.time()
    Report.note(f"claim 4: {k} of {job.n_records:,} records drawn with seed [{job.seed}, crc32('{stem}')]; budgets "
                f"up to {max(budgets)}; first play: {RULES[first_play]}; C = {job.C:g}")

    agree = top_agree = T_agree = wf_agree = q_agree = nw_agree = 0
    f_compared = f_agree = 0
    f_worst = 0.0
    mismatches = []
    for j in range(k):
        log = paper.search(model, c4["profiles"][j], budgets, c4["win"][j], first_play, C=job.C)
        rec_top = [int(x) for x in rec["top"][j]]
        rec_T = int(rec["T_w"][j])
        same_top = [log.top[t] for t in budgets] == rec_top
        same_T = log.T_w == rec_T
        top_agree += same_top
        T_agree += same_T
        agree += same_top and same_T
        wf_agree += log.w_first == int(rec["w_first"][j])
        q_agree += same_float(float(rec["q_at_T"][j]), log.q_at_T)
        nw_agree += log.n_w == int(rec["n_w"][j])
        if same_T:                       # f_at_T belongs to simulation T_w, so it is compared where T_w agrees
            rec_f = float(rec["f_at_T"][j])
            f_compared += 1
            f_agree += same_float(rec_f, log.f_at_T)
            if not (math.isnan(rec_f) or math.isnan(log.f_at_T)):
                f_worst = max(f_worst, abs(rec_f - log.f_at_T))
        if not (same_top and same_T):
            mismatches.append((j, rec_top, rec_T, log))

    # Locate each mismatch. Up to the step where the two runs part they made the same choices, so the U values
    # there were (almost) the same in both and the two best were nearly tied. Try the near-ties of this run before
    # the first visible difference, smallest gap first: if taking the second-best child at one of them reproduces
    # every recorded top move and T_w, the runs part there and that is the gap. Each trial stops at its first
    # visible difference from the record.
    explained = 0
    lines = []
    for j, rec_top, rec_T, log in mismatches:
        diffs = [f"top@{t}: recorded {r}, re-run {log.top[t]}" for t, r in zip(budgets, rec_top) if log.top[t] != r]
        diffs.append(f"T_w: recorded {rec_T}, re-run {log.T_w}" if rec_T != log.T_w else f"T_w equal ({rec_T})")
        t_star = first_difference(budgets, rec_top, rec_T, log)
        candidates = sorted((gap, s, d) for (s, d, gap) in log.near if s <= t_star)
        target = (dict(zip(budgets, rec_top)), rec_T)
        found = None
        for gap, s, d in candidates[:MAX_FLIPS]:
            flipped = paper.search(model, c4["profiles"][j], budgets, c4["win"][j], first_play, force=(s, d),
                                   target=target, C=job.C)
            if flipped.forced and not flipped.diverged and flipped.T_w == rec_T \
                    and [flipped.top[t] for t in budgets] == rec_top:
                found = (s, d, gap)
                break
        root_gaps = [(g, s) for s, g in log.root_gap.items() if s <= t_star]
        g_root, s_root = min(root_gaps) if root_gaps else (float("inf"), 0)
        profile = tuple(int(x) for x in c4["profiles"][j])
        lines.append(f"record {int(c4['sample'][j])} (position {int(c4['pos'][j])}, rows {profile}): "
                     + "; ".join(diffs))
        if found and found[2] < EXPLAIN_GAP:
            explained += 1
            lines.append(f"    explained by one near-tie: at simulation {found[0]} (depth {found[1]}) the two best U "
                         f"values differ by {found[2]:.2e}, and taking the second-best child there reproduces every "
                         f"recorded top move and T_w (the difference first shows at simulation {t_star})")
        elif found:
            lines.append(f"    taking the second-best child at simulation {found[0]} (depth {found[1]}) reproduces "
                         f"the record, but its U-gap {found[2]:.2e} is larger than float rounding explains "
                         f"(< {EXPLAIN_GAP:g})")
        else:
            near = ", ".join(f"{g:.2e} (sim {s}, depth {d})" for g, s, d in candidates[:3]) or "none"
            lines.append(f"    first visible at simulation {t_star}; no single near-tie flip reproduces the record; "
                         f"smallest U-gaps before it: {near}; smallest root U-gap before it: {g_root:.2e} "
                         f"(simulation {s_root})")

    rep.check(f"{tag} recorded top moves and T_w reproduced", explained == len(mismatches),
              f"agreement {agree}/{k} ({100.0 * agree / k:.1f}%): top moves at every budget {top_agree}/{k}, "
              f"T_w {T_agree}/{k}; {len(mismatches)} mismatches, {explained} of them at a float near-tie")
    for line in lines:
        Report.note(line)
    rep.check(f"{tag} f_at_T reproduced", f_agree == f_compared,
              f"{f_agree}/{f_compared} records whose T_w agrees have f_at_T within 1e-6 of the re-run "
              f"(max |difference| {f_worst:.1e})")
    Report.note(f"also compared: w_first {wf_agree}/{k}, q_at_T within 1e-6 {q_agree}/{k}, n_w {nw_agree}/{k}"
                f" ({time.time() - t0:.0f} s)")


def second_pass(rep, jobs, profiles, replays=()):
    """Claims 3 and 4, one checkpoint at a time: load the network, compute its logits once at every position that
    claim 3 needs for the files using it, then check those files."""
    groups = {}
    for job in jobs:
        if job.c3 is not None or job.c4 is not None:
            groups.setdefault(str(job.checkpoint), []).append(job)
    if not groups and not replays:
        return
    if groups:
        section("Claims 3 and 4: priors and searches from each checkpoint")
    sums = {name: file_md5(PAPER_DIR / name) for name in PAPER_MD5}
    rep.check("authors' files", sums == PAPER_MD5,
              "third_party/paper/{chomp,mcts,resnet}.py have the md5 sums of PROBLEM.md Sec. 1"
              if sums == PAPER_MD5 else f"md5 sums {sums}")
    paper = Paper()
    for checkpoint, group in groups.items():
        path = Path(checkpoint)
        print(f"\n-- checkpoint {show(path)}: {', '.join(job.stem for job in group)}", flush=True)
        if not path.exists():
            for job in group:
                rep.check(f"{job.stem} checkpoint", False, f"{show(path)} not found, so claims 3 and 4 cannot be "
                                                           f"checked")
            continue
        t0 = time.time()
        model = paper.load_network(path)
        needed = [job.c3["pos"] for job in group if job.c3 is not None]
        table = NetworkTable(paper, model, np.concatenate(needed), profiles) if needed else None
        if table is not None:
            Report.note(f"network table: logits at {len(table.positions):,} positions, computed once "
                        f"({time.time() - t0:.0f} s)")
        for job in group:
            print(f"\n-- {job.stem}", flush=True)
            try:
                if job.c3 is not None:
                    claim3(rep, job, table, profiles)
                if job.c4 is not None:
                    claim4(rep, job, paper, model)
            except Exception as exc:                   # one broken file must not hide the others
                rep.check(f"{job.stem} claims 3-4 ran", False, f"{type(exc).__name__}: {exc}")
        del table, model
        gc.collect()
    if replays:
        replay_pass(rep, paper, replays)


# ======================================================================================================================
# Part 4. Trace measures (claim 5: self-play logs; claim 6: trace games of the final networks)
# ======================================================================================================================

SELFPLAY_FIELDS = ("it", "game", "ply", "pos", "action", "action_is_win", "top_is_win", "T_w", "q_w_end", "q_other_end")
PLAY_FIELDS = ("game", "ply", "pos", "action", "action_is_win", "w_tried", "q_w_end", "q_other_end", "iteration", "run",
               "first_play", "C", "searches")
PLAY_RE = re.compile(r"^(?P<arm>.+)_s(?P<seed>\d+)$")
N_PLAY_GAMES = 100         # Sec. 6: 100 games per trace file


def is_none(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def values_equal(stored, mine, exact=False):
    """A stored JSON value against a recomputed one. None / NaN match only each other; counts must be equal; other
    numbers are equal within TRACE_TOL (relative, at least absolute)."""
    if is_none(stored) or is_none(mine):
        return is_none(stored) and is_none(mine)
    if isinstance(stored, bool) or not isinstance(stored, (int, float)):
        return False
    if exact:
        return float(stored) == float(mine)
    return abs(stored - mine) <= TRACE_TOL * max(1.0, abs(mine))


COUNT_NAMES = {"games", "perfect", "labeled", "match", "winning_moves_at_start", "games_winning_move_tried",
               "iteration", "searches"}


def compare_object(rep, label, stored, mine):
    """One check: every recomputed key is present in the stored object and equal; stored keys we do not recompute are
    reported."""
    if not isinstance(stored, dict):
        rep.check(label, False, f"expected an object, found {type(stored).__name__}")
        return
    bad = []
    for key, value in mine.items():
        if key not in stored:
            bad.append(f"{key}: missing (recomputed {value})")
        elif isinstance(value, str):
            if stored[key] != value:
                bad.append(f"{key}: stored {stored[key]!r}, recomputed {value!r}")
        elif isinstance(value, dict):
            sub = stored[key]
            if not isinstance(sub, dict):
                bad.append(f"{key}: not an object")
                continue
            for k2, v2 in value.items():
                if k2 not in sub:
                    bad.append(f"{key}.{k2}: missing (recomputed {v2})")
                elif not values_equal(sub[k2], v2, exact=k2 in COUNT_NAMES):
                    bad.append(f"{key}.{k2}: stored {sub[k2]}, recomputed {v2}")
            extra = sorted(set(sub) - set(value))
            if extra:
                Report.note(f"{label}: stored keys of {key} that are not recomputed: {extra}")
        elif not values_equal(stored[key], value, exact=key in COUNT_NAMES):
            bad.append(f"{key}: stored {stored[key]}, recomputed {value}")
    extra = sorted(set(stored) - set(mine))
    if extra:
        Report.note(f"{label}: stored keys that are not recomputed: {extra}")
    rep.check(label, not bad, f"{len(mine)} entries recomputed" if not bad else "; ".join(bad[:6]))


def structure(rep, tag, R, b):
    """Checks from the records alone (claim 6; the same holds for the self-play logs, Sec. 6): every game starts at the
    full board, its plies are 0, 1, 2, ..., the position at ply k + 1 is the position at ply k after `action`, every
    action is legal, and the last move of each game takes (0, 0) and no earlier move does.
    R: arrays game, ply, pos, action, all of the same length. Returns the records in the order (game, ply) as a dict
    with the extra entries `first` (index of each game's first record) and `count`, or None when the indices are
    unusable."""
    n = len(R["pos"])
    order = np.lexsort((R["ply"], R["game"]))
    S = {k: np.asarray(v)[order] for k, v in R.items()}
    game, ply = S["game"].astype(np.int64), S["ply"].astype(np.int64)
    pos, action = S["pos"].astype(np.int64), S["action"].astype(np.int64)
    in_range = bool(((pos >= 0) & (pos < b.n)).all() and ((action >= 0) & (action < b.A)).all())
    if not rep.check(f"{tag}: positions and actions are in range", in_range, f"{n:,} records"):
        return None
    legal = b.present[pos, action]
    rep.check(f"{tag}: every action is legal at its position", legal.all(), f"{int((~legal).sum())} illegal actions")
    ids, first, count = np.unique(game, return_index=True, return_counts=True)
    consecutive = np.array_equal(ply, np.arange(n) - np.repeat(first, count))
    rep.check(f"{tag}: plies of each game are 0, 1, 2, ...", consecutive, f"{len(ids):,} games, {n:,} plies")
    starts = bool((pos[first] == b.full_board()).all())
    rep.check(f"{tag}: every game starts at the full board", starts, f"{len(ids):,} games")
    nxt = b.index_of(b.play(b.profiles[pos], action))
    same = game[1:] == game[:-1]
    n_bad = int((nxt[:-1][same] != pos[1:][same]).sum())
    rep.check(f"{tag}: the position at ply k + 1 is the position at ply k after the action", n_bad == 0,
              f"{n_bad} of {int(same.sum()):,} steps differ")
    last = first + count - 1
    ends = bool((action[last] == 0).all())
    early = action == 0
    early[last] = False
    rep.check(f"{tag}: the last move of each game takes (0, 0) and no earlier move does", ends and not early.any(),
              f"{int((action[last] != 0).sum())} games do not end with (0, 0); {int(early.sum())} earlier (0, 0) moves")
    S["first"], S["count"] = first, count
    return S


def game_stats(S, labeled, win):
    """Per game (Sec. 6 claim 5): perfect, number of labeled plies, number of them that follow the oracle, chain
    (longest run of consecutive 1s in `win` over the labeled plies only), first fail (the `ply` of the first labeled
    ply whose move is not winning; NaN for a perfect game)."""
    G = len(S["first"])
    out = {"perfect": np.ones(G, dtype=bool), "labeled": np.zeros(G, dtype=np.int64),
           "match": np.zeros(G, dtype=np.int64), "chain": np.zeros(G, dtype=np.int64),
           "first_fail": np.full(G, np.nan)}
    for g in range(G):
        sl = slice(int(S["first"][g]), int(S["first"][g] + S["count"][g]))
        L = labeled[sl]
        w = win[sl][L]
        pl = S["ply"][sl][L]
        out["labeled"][g], out["match"][g] = int(L.sum()), int(w.sum())
        bad = np.flatnonzero(~w)
        if len(bad):
            out["perfect"][g], out["first_fail"][g] = False, float(pl[bad[0]])
        best = cur = 0
        for x in w.tolist():
            cur = cur + 1 if x else 0
            best = max(best, cur)
        out["chain"][g] = best
    return out


def pool(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def sample_sd(x):
    return float(np.std(x, ddof=1)) if len(x) >= 2 else None


def measures(st):
    """The measures of claim 5 for a set of games (one seed, or the games of an arm's seeds pooled)."""
    n = len(st["perfect"])
    lab, mat = int(st["labeled"].sum()), int(st["match"].sum())
    ff = st["first_fail"][~st["perfect"]]
    return {"games": n, "perfect": int(st["perfect"].sum()), "perfect_share": float(st["perfect"].mean()),
            "labeled": lab, "match": mat, "match_rate": mat / lab if lab else None,
            "chain_mean": float(st["chain"].mean()), "chain_sd": sample_sd(st["chain"]),
            "first_fail_mean": float(ff.mean()) if len(ff) else None, "first_fail_sd": sample_sd(ff)}


def mean_or_none(x):
    return float(np.mean(x)) if len(x) else None


def read_arrays(path, fields):
    z = np.load(path, allow_pickle=False)
    missing = [k for k in fields if k not in z.files]
    return z, missing


# ---- claim 5 ----------------------------------------------------------------------------------------------------

def selfplay_logs(runs):
    """{arm: {seed: (i, path)}}: for each run, the log of the largest iteration present."""
    found = {}
    if not runs.is_dir():
        return found
    for arm_dir in sorted(p for p in runs.iterdir() if p.is_dir()):
        for seed_dir in sorted(arm_dir.glob("seed_*")):
            m = re.fullmatch(r"seed_(\d+)", seed_dir.name)
            logs = [(int(mm.group(1)), f) for f in seed_dir.glob("selfplay_*.npz")
                    if (mm := re.fullmatch(r"selfplay_(\d+)\.npz", f.name))]
            if m and logs:
                found.setdefault(arm_dir.name, {})[int(m.group(1))] = max(logs)
    return found


def claim5(rep, b, runs, traces_path):
    section("Claim 5: trace measures from the last self-play logs (results/traces.json)")
    t0 = time.time()
    logs = selfplay_logs(runs)
    rep.check("claim5 self-play logs found", bool(logs),
              f"{sum(len(v) for v in logs.values())} runs of {len(logs)} arms in {show(runs)}" if logs
              else f"no runs/<arm>/seed_<s>/selfplay_<i>.npz in {show(runs)}")
    if not traces_path.exists():
        rep.check("claim5 traces.json found", False, f"{show(traces_path)} does not exist")
        return
    traces = json.loads(traces_path.read_text())
    rep.check("claim5 traces.json layout", isinstance(traces.get("definition"), str) and isinstance(traces.get("arms"), dict),
              "keys 'definition' (text) and 'arms' (object)")
    stored_arms = traces.get("arms", {}) if isinstance(traces.get("arms"), dict) else {}
    missing = sorted(set(stored_arms) - set(logs))
    rep.check("claim5 every arm of traces.json has self-play logs", not missing,
              f"{len(stored_arms)} arms in traces.json" + (f"; no logs for {missing}" if missing else ""))
    unlisted = sorted(set(logs) - set(stored_arms))
    if unlisted:
        Report.note(f"arms with self-play logs that traces.json does not list (nothing to compare): {unlisted}")
    for arm in sorted(set(stored_arms) & set(logs)):
        seeds = logs[arm]
        per_seed, parts = {}, []
        for seed in sorted(seeds):
            i, path = seeds[seed]
            tag = f"claim5 {arm} s{seed} (selfplay_{i})"
            try:
                z, miss = read_arrays(path, SELFPLAY_FIELDS)
                if not rep.check(f"{tag} fields", not miss, f"missing {miss}" if miss else ""):
                    continue
                R = {k: z[k] for k in SELFPLAY_FIELDS}
                n = len(R["pos"])
                if not rep.check(f"{tag} arrays have one length", all(len(v) == n for v in R.values() if v.ndim) and n > 0,
                                 f"{n:,} records"):
                    continue
                rep.check(f"{tag} it = {i}", bool((R["it"].astype(np.int64) == i).all()), "the `it` field of every record")
                S = structure(rep, tag, {k: R[k] for k in R if k != "it"}, b)
                if S is None:
                    continue
                pos, action = S["pos"].astype(np.int64), S["action"].astype(np.int64)
                n_pos = b.grundy[pos] > 0
                win = b.win[pos, action]                               # not (0, 0) and leads to a P-position (Sec. 2)
                n_diff = int((S["action_is_win"].astype(bool) != win).sum())
                rep.check(f"{tag} action_is_win agrees with the oracle", n_diff == 0, f"{n_diff} of {n:,} records differ")
                T_w, tiw = S["T_w"].astype(np.int64), S["top_is_win"].astype(np.int64)
                bad = int(((tiw == 1) & ~n_pos).sum()) + int(((T_w >= 1) & ~n_pos).sum()) + int(((T_w < 1) & (T_w != -1)).sum()) \
                    + int(((tiw != 0) & (tiw != 1)).sum())
                rep.check(f"{tag} search fields are consistent", bad == 0,
                          "top_is_win = 1 and T_w >= 1 only at N-positions, T_w is -1 or >= 1, top_is_win is 0 or 1: "
                          f"{bad} violations")
                st = game_stats(S, n_pos, win)
                parts.append(st)
                p0 = S["ply"].astype(np.int64) == 0
                qw, qo = S["q_w_end"].astype(np.float64)[p0], S["q_other_end"].astype(np.float64)[p0]
                tried = T_w[p0] >= 0
                opening = {"games": int(p0.sum()), "winning_moves_at_start": len(b.winning_actions(b.full_board())),
                           "games_winning_move_tried": int(tried.sum()),
                           "winning_valued_below_losing": float((qw[tried] < qo[tried]).mean()) if tried.any() else None,
                           "played_move_wins": float(win[p0].mean()),
                           "top_move_wins": float(tiw[p0].mean()),
                           "winning_move_never_tried": float((T_w[p0] < 0).mean()),
                           "best_value_winning_move": mean_or_none(qw[~np.isnan(qw)]),
                           "best_value_losing_move": mean_or_none(qo[~np.isnan(qo)])}
                per_seed[seed] = {"iteration": i, **measures(st), "opening": opening}
            except Exception as exc:
                rep.check(f"{tag} readable", False, f"{type(exc).__name__}: {exc}")
        entry = stored_arms[arm]
        if not isinstance(entry, dict) or "pooled" not in entry or "per_seed" not in entry:
            rep.check(f"claim5 {arm} layout", False, "needs 'pooled' and 'per_seed'")
            continue
        rep.check(f"claim5 {arm} seeds", set(entry["per_seed"]) == {str(s) for s in seeds},
                  f"traces.json has seeds {sorted(entry['per_seed'])}, the runs have {sorted(seeds)}")
        for seed, mine in per_seed.items():
            compare_object(rep, f"claim5 {arm} s{seed} per-seed numbers", entry["per_seed"].get(str(seed)), mine)
        if len(per_seed) == len(seeds):
            compare_object(rep, f"claim5 {arm} pooled numbers", entry["pooled"], measures(pool(parts)))
        else:
            rep.check(f"claim5 {arm} pooled numbers", False, "some seed could not be recomputed")
    Report.note(f"claim 5 took {time.time() - t0:.1f} s")


# ---- claim 6 ----------------------------------------------------------------------------------------------------

def scalar(z, key):
    return z[key].item() if np.ndim(z[key]) == 0 else z[key].reshape(-1)[0].item()


def claim6(rep, b, args, runs):
    """Returns the replay jobs for the second pass."""
    section("Claim 6: trace games of the final networks (results/play_traces.json)")
    t0 = time.time()
    folder, json_path = resolve_path(args.play_traces_dir), resolve_path(args.play_traces)
    files = sorted(f for f in folder.glob("*.npz") if PLAY_RE.match(f.stem)) if folder.is_dir() else []
    rep.check("claim6 trace-game files found", bool(files), f"{len(files)} files in {show(folder)}")
    if not json_path.exists():
        rep.check("claim6 play_traces.json found", False, f"{show(json_path)} does not exist")
        return []
    stored = json.loads(json_path.read_text())
    rep.check("claim6 play_traces.json layout", isinstance(stored.get("definition"), str)
              and isinstance(stored.get("arms"), dict), "keys 'definition' (text) and 'arms' (object)")
    stored_arms = stored.get("arms", {}) if isinstance(stored.get("arms"), dict) else {}
    by_arm = {}
    for f in files:
        m = PLAY_RE.match(f.stem)
        by_arm.setdefault(m["arm"], {})[int(m["seed"])] = f
    missing = sorted(set(stored_arms) - set(by_arm))
    rep.check("claim6 every arm of play_traces.json has trace-game files", not missing,
              f"{len(stored_arms)} arms in play_traces.json" + (f"; no files for {missing}" if missing else ""))
    unlisted = sorted(set(by_arm) - set(stored_arms))
    if unlisted:
        Report.note(f"arms with trace-game files that play_traces.json does not list (nothing to compare): {unlisted}")
    replays = []
    full = b.full_board()
    n_win_full = len(b.winning_actions(full))
    for arm in sorted(set(stored_arms) & set(by_arm)):
        seeds = by_arm[arm]
        per_seed, parts, after_first = {}, [], [0, 0]
        for seed in sorted(seeds):
            path = seeds[seed]
            tag = f"claim6 {arm} s{seed}"
            try:
                z, miss = read_arrays(path, PLAY_FIELDS)
                if not rep.check(f"{tag} fields", not miss, f"missing {miss}" if miss else ""):
                    continue
                n = len(z["pos"])
                if not rep.check(f"{tag} arrays have one length", n > 0 and all(
                        len(z[k]) == n for k in ("game", "ply", "action", "action_is_win", "w_tried", "q_w_end",
                                                 "q_other_end")), f"{n:,} records"):
                    continue
                iteration, run, searches = int(scalar(z, "iteration")), str(scalar(z, "run")), int(scalar(z, "searches"))
                fp_name, C = str(scalar(z, "first_play")), float(scalar(z, "C"))
                # --- the run's settings
                rep.check(f"{tag} first_play is a rule of Sec. 3", fp_name in PLAY_RULE_NAMES, f"first_play = {fp_name!r}")
                fp = PLAY_RULE_NAMES.get(fp_name, 0)
                if arm in RULE_OF_ARM:
                    rep.check(f"{tag} settings match the arm", fp == RULE_OF_ARM[arm] and C == C_OF_ARM[arm]
                              and searches == SEARCHES_OF_ARM[arm],
                              f"arm {arm} is trained with first play {RULE_OF_ARM[arm]}, C = {C_OF_ARM[arm]:g}, "
                              f"S = {SEARCHES_OF_ARM[arm]} (Secs. 4, 6); the file has {fp_name}, C = {C:g}, "
                              f"searches = {searches}")
                else:
                    Report.note(f"arm '{arm}' is not an arm of Sec. 4: first play, C and searches are taken from the file")
                parts_of_run = re.split(r"[\\/]+", run)
                rep.check(f"{tag} run names the arm and seed", arm in parts_of_run and f"seed_{seed}" in parts_of_run,
                          f"run = {run!r}")
                ckpt_dir = runs / arm / f"seed_{seed}"
                present = sorted(int(mm.group(1)) for f in ckpt_dir.glob("model_*.pt")
                                 if (mm := re.fullmatch(r"model_(\d+)\.pt", f.name)))
                if present:
                    rep.check(f"{tag} iteration is the largest checkpoint present", iteration == present[-1],
                              f"iteration {iteration}, checkpoints present up to {present[-1]}")
                else:
                    Report.note(f"{show(ckpt_dir)} has no checkpoints here; the iteration cannot be checked")
                # --- the records
                R = {k: z[k] for k in ("game", "ply", "pos", "action", "action_is_win", "w_tried", "q_w_end", "q_other_end")}
                S = structure(rep, tag, R, b)
                if S is None:
                    continue
                ids = np.unique(S["game"])
                rep.check(f"{tag} games are 0..{N_PLAY_GAMES - 1}", np.array_equal(ids, np.arange(N_PLAY_GAMES)),
                          f"{len(ids)} games")
                pos, action, ply = S["pos"].astype(np.int64), S["action"].astype(np.int64), S["ply"].astype(np.int64)
                n_pos = b.grundy[pos] > 0
                win = b.win[pos, action]
                n_diff = int((S["action_is_win"].astype(bool) != win).sum())
                rep.check(f"{tag} action_is_win agrees with the oracle", n_diff == 0, f"{n_diff} of {n:,} records differ")
                wt = S["w_tried"].astype(bool)
                qw, qo = S["q_w_end"].astype(np.float64), S["q_other_end"].astype(np.float64)
                bad_iff = int((wt != ~np.isnan(qw)).sum())
                bad_play = int((win & ~wt).sum())
                bad_p = int((wt & ~n_pos).sum())
                bad_rng = int(((qw < 0) | (qw > 1) | (qo < 0) | (qo > 1)).sum())
                rep.check(f"{tag} search fields are consistent", bad_iff == bad_play == bad_p == bad_rng == 0,
                          f"w_tried = 1 exactly when q_w_end is not NaN: {bad_iff} violations; w_tried = 1 whenever "
                          f"the move played wins: {bad_play}; w_tried = 0 at P-positions: {bad_p}; Q values outside "
                          f"[0, 1]: {bad_rng}")
                st = game_stats(S, n_pos, win)
                parts.append(st)
                later = ply > 0
                after_first[0] += int((n_pos & later & win).sum())
                after_first[1] += int((n_pos & later).sum())
                p0 = ply == 0
                t0m = wt[p0]
                opening = {"games": int(p0.sum()), "winning_moves_at_start": n_win_full,
                           "played_move_wins": float(win[p0].mean()),
                           "winning_move_tried": float(t0m.mean()),
                           "winning_valued_below_losing": float((qw[p0][t0m] < qo[p0][t0m]).mean()) if t0m.any() else None,
                           "best_value_winning_move": mean_or_none(qw[p0][t0m]),
                           "best_value_losing_move": mean_or_none(qo[p0][~np.isnan(qo[p0])])}
                per_seed[seed] = {"iteration": iteration, "searches": searches, "C": C, "first_play": fp_name,
                                  **measures(st), "opening": opening}
                if seed == 0 and args.replay_games > 0:
                    games = {}
                    for g in range(min(args.replay_games, len(S["first"]))):
                        a, c = int(S["first"][g]), int(S["first"][g] + S["count"][g])
                        games[int(S["game"][a])] = {"action": action[a:c].copy(), "win": b.win[pos[a:c]].copy(),
                                                    "w_tried": wt[a:c].copy(), "q_w_end": qw[a:c].copy(),
                                                    "q_other_end": qo[a:c].copy()}
                    replays.append({"arm": arm, "seed": seed, "first_play": fp, "C": C, "searches": searches,
                                    "checkpoint": ckpt_dir / f"model_{iteration}.pt", "games": games})
            except Exception as exc:
                rep.check(f"{tag} readable", False, f"{type(exc).__name__}: {exc}")
        entry = stored_arms[arm]
        if not isinstance(entry, dict) or "pooled" not in entry or "per_seed" not in entry:
            rep.check(f"claim6 {arm} layout", False, "needs 'pooled' and 'per_seed'")
            continue
        rep.check(f"claim6 {arm} seeds", set(entry["per_seed"]) == {str(s) for s in seeds},
                  f"play_traces.json has seeds {sorted(entry['per_seed'])}, the files have {sorted(seeds)}")
        for seed, mine in per_seed.items():
            compare_object(rep, f"claim6 {arm} s{seed} per-seed numbers", entry["per_seed"].get(str(seed)), mine)
        if len(per_seed) == len(seeds):
            pooled = measures(pool(parts))
            pooled["match_after_first_ply"] = after_first[0] / after_first[1] if after_first[1] else None
            compare_object(rep, f"claim6 {arm} pooled numbers", entry["pooled"], pooled)
        else:
            rep.check(f"claim6 {arm} pooled numbers", False, "some seed could not be recomputed")
    Report.note(f"claim 6 (records) took {time.time() - t0:.1f} s")
    return replays


def replay_pass(rep, paper, replays):
    """Claim 6, last part: the first games of seed 0 of each arm are played again from the checkpoint, as [KRY]'s
    play.py does in mode "ava" (single-game MCTS.search, root noise 0.25 / 0.3, the run's own first play, C and number
    of searches, move = np.argmax of the visit shares, np.random.seed(g) and torch.manual_seed(g) before game g, one
    thread, CPU, eval mode), and compared ply by ply with the record. A difference is reported and does not fail."""
    import torch
    section("Claim 6: replay of the first games of seed 0 of each arm")
    for rp in replays:
        arm, path = rp["arm"], rp["checkpoint"]
        tag = f"claim6 replay {arm} s{rp['seed']}"
        if not path.exists():
            rep.check(f"{tag} checkpoint", False, f"{show(path)} not found, so the replay cannot run")
            continue
        t0 = time.time()
        try:
            model = paper.load_network(path, threads=1)
            args = {"C": rp["C"], "num_searches": rp["searches"], "dirichlet_epsilon": 0.25, "dirichlet_alpha": 0.3}
            paper.use("plain")
            Trace.first_play = rp["first_play"]
            n_same = 0
            for g, rec in sorted(rp["games"].items()):
                np.random.seed(g)
                torch.manual_seed(g)
                mcts = paper.mcts.MCTS(paper.game, args, model)
                state = paper.game.get_initial_state()
                n_ply, same_fields, parted = len(rec["action"]), 0, None
                for k in range(n_ply):
                    probs = mcts.search(state)
                    action = int(np.argmax(probs))
                    root, Trace.root = Trace.root, None
                    qs = {ch.action_taken: as_float(1 - ((ch.value_sum / ch.visit_count) + 1) / 2)
                          for ch in root.children if ch.visit_count > 0}
                    free_tree(root)
                    wrow = rec["win"][k]
                    qw = max((q for a, q in qs.items() if wrow[a]), default=float("nan"))
                    qo = max((q for a, q in qs.items() if not wrow[a]), default=float("nan"))
                    same_fields += (bool(rec["w_tried"][k]) == (not math.isnan(qw))
                                    and same_float(float(rec["q_w_end"][k]), qw, 1e-5)
                                    and same_float(float(rec["q_other_end"][k]), qo, 1e-5))
                    if action != int(rec["action"][k]):
                        parted = (k, int(rec["action"][k]), action)
                        break
                    if action == 0:
                        break
                    state = paper.game.get_next_state(state, action)
                if parted is None:
                    n_same += 1
                    Report.note(f"{arm} game {g}: all {n_ply} plies replayed with the recorded moves; w_tried, q_w_end "
                                f"and q_other_end (within 1e-5) agree at {same_fields}/{n_ply} plies")
                else:
                    Report.note(f"REPLAY MISMATCH arm {arm}, game {g}, ply {parted[0]}: recorded move {parted[1]}, "
                                f"replayed move {parted[2]} (the first {parted[0]} plies agree)")
            rep.check(f"{tag} ran", True, f"{n_same}/{len(rp['games'])} games replayed identically move for move "
                                          f"(first play {RULES[rp['first_play']]}, C = {rp['C']:g}, {rp['searches']} "
                                          f"searches; {time.time() - t0:.0f} s); a mismatch does not fail the check")
        except Exception as exc:
            rep.check(f"{tag} ran", False, f"{type(exc).__name__}: {exc}")
        finally:
            paper.use("traced")
            Trace.first_play = 0
            torch.set_num_threads(2)


# ======================================================================================================================
# Main
# ======================================================================================================================

class Context:
    """What the first pass shares: the report, the oracle, the options and the checkpoint map."""

    def __init__(self, rep, board, claims, args, checkpoint_map):
        self.rep, self.board, self.claims, self.args, self.checkpoint_map = rep, board, claims, args, checkpoint_map

    def checkpoint(self, stem, m):
        """The checkpoint of a result file: from --checkpoint-map (by stem, or by the stem without _long), else
        runs/<net>/seed_<seed>/model_<i>.pt with net from the arm (Sec. 6 "File names")."""
        base = f"{m['arm']}_s{m['seed']}_it{m['it']}"
        for key in (stem, base):
            if key in self.checkpoint_map:
                return resolve_path(self.checkpoint_map[key])
        net = NET_OF_ARM.get(m["arm"], m["arm"])
        return resolve_path(Path(self.args.runs) / net / f"seed_{int(m['seed'])}" / f"model_{int(m['it'])}.pt")


def check_file(ctx, path, summary, long):
    """First pass for one result file: consistency checks and claim 2; returns what claims 3 and 4 need (or None)."""
    rep, b, claims, args = ctx.rep, ctx.board, ctx.claims, ctx.args
    stem = path.stem
    m = (LONG_RE if long else STEM_RE).match(stem)
    print(f"\n-- {path.name}", flush=True)
    try:
        z = np.load(path, allow_pickle=False)
        missing = [k for k in RESULT_FIELDS if k not in z.files]
        if not rep.check(f"{stem} fields", not missing, f"missing {missing}" if missing else ""):
            return None
        R = {k: z[k] for k in RESULT_FIELDS}
        first_play = R["first_play"]
        if not rep.check(f"{stem} first_play", first_play.size == 1 and int(first_play.reshape(-1)[0]) in (0, 1, 2),
                         f"value {first_play.tolist()}"):
            return None
        first_play = int(first_play.reshape(-1)[0])
        C_stored = "C" in z.files
        C = float(np.asarray(z["C"]).reshape(-1)[0]) if C_stored else float(C_PUCT)
        Report.note(f"{len(R['pos']):,} records, budgets {[int(t) for t in R['budgets']]}, "
                    f"first play: {RULES[first_play]}, C = {C:g}" + ("" if C_stored else " (no C in the file)"))
        if not consistency(rep, stem, R, b, m["arm"], first_play, long, C, C_stored):
            return None
        if not (math.isfinite(C) and C > 0):
            return None
        if not long and 2 in claims:
            claim2(rep, stem, R, summary.get(stem) if summary is not None else None, b)
        if 4 in claims and args.sample <= 0:
            Report.note("claim 4 not run (--sample 0)")
        if claims & {3, 4}:
            return FileJob(stem, R, b, first_play, ctx.checkpoint(stem, m), claims, args.sample, args.seed, C)
    except Exception as exc:                       # one broken file must not hide the others
        rep.check(f"{stem} readable", False, f"{type(exc).__name__}: {exc}")
    return None


def check_folder(ctx, folder, summary_path, long):
    rep = ctx.rep
    pattern, kind = (LONG_RE, "long-budget result files") if long else (STEM_RE, "result files")
    section(f"{kind.capitalize()} in {show(folder)}" + ("" if long else f", summary {show(summary_path)}"))
    files = sorted(folder.glob("*.npz")) if folder.is_dir() else []
    result_files = [f for f in files if pattern.match(f.stem)]
    skipped = [f.name for f in files if not pattern.match(f.stem)]
    if skipped:
        Report.note(f"not {kind} (the name is not <arm>_s<seed>_it<i>{'_long' if long else ''}.npz), "
                    f"skipped: {skipped}")
    rep.check(f"{kind} found", bool(result_files),
              f"{len(result_files)} files" if result_files else f"none in {show(folder)}")
    summary = None
    if not long and 2 in ctx.claims:
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            stems = {f.stem for f in result_files}
            orphans = sorted(k for k in summary if k not in stems)
            rep.check("summary entries have result files", not orphans,
                      f"{len(summary)} entries" + (f"; no result file for {orphans}" if orphans else ""))
        else:
            rep.check("summary found", False, f"{show(summary_path)} does not exist")
    jobs = [check_file(ctx, f, summary, long) for f in result_files]
    return [job for job in jobs if job is not None]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/eval", help="folder of result files <arm>_s<seed>_it<i>.npz")
    ap.add_argument("--summary", default="results/summary.json", help="summary JSON (Sec. 6)")
    ap.add_argument("--long", default=None, metavar="DIR",
                    help="also check the long-budget files <stem>_long.npz in DIR (consistency, claims 3 and 4)")
    ap.add_argument("--checkpoint-map", default=None,
                    help="JSON object (inline, or a path to a JSON file) mapping result-file stem to checkpoint; "
                         "other stems use runs/<net>/seed_<seed>/model_<i>.pt (Sec. 6 'File names')")
    ap.add_argument("--sample", type=int, default=30, help="records re-searched per result file in claim 4")
    ap.add_argument("--seed", type=int, default=0, help="seed of the claim-4 sample (combined with the stem)")
    ap.add_argument("--quick", action="store_true", help="claim 1 only, on the small boards only")
    ap.add_argument("--claims", default="1,2,3,4,5,6", help="which claims to check, e.g. 2,3 (default all)")
    ap.add_argument("--runs", default="runs", help="folder of runs/<arm>/seed_<s>/ (checkpoints, self-play logs)")
    ap.add_argument("--traces", default="results/traces.json", help="trace measures JSON (claim 5)")
    ap.add_argument("--play-traces-dir", default="results/play_traces", help="folder of <arm>_s<seed>.npz (claim 6)")
    ap.add_argument("--play-traces", default="results/play_traces.json", help="trace-game measures JSON (claim 6)")
    ap.add_argument("--replay-games", type=int, default=2,
                    help="claim 6: games of seed 0 of each arm replayed from the checkpoint (0 = no replay)")
    return ap.parse_args()


def main():
    args = parse_args()
    rep = Report()
    start = time.time()
    claims = {int(x) for x in args.claims.split(",") if x.strip()}
    print("verify.py: independent checker for PROBLEM.md Sec. 6")

    if args.quick:
        claim1(rep, quick=True)
        Report.note("--quick: claims 2-4 not run")
        return finish(rep, start)

    board = claim1(rep, quick=False) if 1 in claims else None
    if not claims & {2, 3, 4, 5, 6}:
        return finish(rep, start)
    if board is None:
        board = Board(H, W, tables=True)

    checkpoint_map = {}
    if args.checkpoint_map:
        text = args.checkpoint_map.strip()
        checkpoint_map = json.loads(text if text.startswith("{") else resolve_path(text).read_text())
    ctx = Context(rep, board, claims, args, checkpoint_map)
    jobs = []
    if claims & {2, 3, 4}:
        jobs = check_folder(ctx, resolve_path(args.results), resolve_path(args.summary), long=False)
        if args.long:
            jobs += check_folder(ctx, resolve_path(args.long), None, long=True)
    runs, replays = resolve_path(args.runs), []
    if 5 in claims:
        claim5(rep, board, runs, resolve_path(args.traces))
    if 6 in claims:
        replays = claim6(rep, board, args, runs)

    # Second pass: only the profiles (0.8 MB) are kept from the oracle; its tables are freed before torch loads.
    profiles = board.profiles
    ctx.board = board = None
    gc.collect()
    second_pass(rep, jobs, profiles, replays)
    return finish(rep, start)


def finish(rep, start):
    print(f"\n(total {time.time() - start:.0f} s)")
    print("ALL PASS" if not rep.failures else "FAIL: " + "; ".join(rep.failures))
    return 0 if not rep.failures else 1


if __name__ == "__main__":
    sys.exit(main())
