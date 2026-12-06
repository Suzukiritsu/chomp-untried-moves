"""Exact solution of rectangular Chomp: every position, its Grundy value and its winning moves.

Conventions follow Kong, Ram and Yu (arXiv:2607.08984) and their code: H rows, W columns, the poisoned
square is (0, 0), a move (r, c) removes every square (r', c') with r' >= r and c' >= c, and the action
index is r * W + c. A position is its row-length profile s = (s_0, ..., s_{H-1}), non-increasing, with
s_0 >= 1 (the poisoned square is still there). Taking the poisoned square loses at once, so it never
counts as a winning move; the Grundy value is the mex over the other moves (as in the paper's grundy.cpp).
"""
import sys
import numpy as np


def profiles(H, W):
    """All non-increasing profiles of length H with entries in [0, W] and s_0 >= 1, in a fixed order."""
    out = []

    def rec(prefix, cap):
        if len(prefix) == H:
            out.append(tuple(prefix))
            return
        lo = 1 if not prefix else 0
        for v in range(lo, cap + 1):
            prefix.append(v)
            rec(prefix, v)
            prefix.pop()

    rec([], W)
    return out


def solve(H, W):
    P = profiles(H, W)
    index = {p: i for i, p in enumerate(P)}
    n = len(P)
    size = np.array([sum(p) for p in P], dtype=np.int32)
    # moves in CSR form; child = -1 marks the poisoned square
    ptr = [0]
    act, child = [], []
    for p in P:
        for r in range(H):
            for c in range(p[r]):
                a = r * W + c
                if r == 0 and c == 0:
                    act.append(a)
                    child.append(-1)
                    continue
                q = p[:r] + tuple(min(x, c) for x in p[r:])
                act.append(a)
                child.append(index[q])
        ptr.append(len(act))
    ptr = np.array(ptr, dtype=np.int64)
    act = np.array(act, dtype=np.int16)
    child = np.array(child, dtype=np.int32)
    # Grundy values in order of increasing size (every child is smaller)
    g = np.full(n, -1, dtype=np.int32)
    for i in np.argsort(size, kind="stable"):
        seen = set()
        for m in range(ptr[i], ptr[i + 1]):
            j = child[m]
            if j >= 0:
                seen.add(int(g[j]))
        v = 0
        while v in seen:
            v += 1
        g[i] = v
    win = np.zeros(len(act), dtype=bool)
    ok = child >= 0
    win[ok] = g[child[ok]] == 0
    return P, index, size, ptr, act, child, g, win


def main():
    H, W = int(sys.argv[1]), int(sys.argv[2])
    out = sys.argv[3]
    P, index, size, ptr, act, child, g, win = solve(H, W)
    np.savez_compressed(out, H=H, W=W, profiles=np.array(P, dtype=np.int8), size=size,
                        ptr=ptr, act=act, child=child, grundy=g, win=win)
    n = len(P)
    nwin = np.add.reduceat(win.astype(np.int32), ptr[:-1])
    nmov = np.diff(ptr) - 1  # legal moves other than the poisoned square
    full = index[tuple([W] * H)]
    print(f"{H}x{W}: positions {n}, P-positions {(g == 0).sum()}, N-positions {(g != 0).sum()}")
    print(f"start position: Grundy {g[full]}, winning actions {sorted(int(act[m]) for m in range(ptr[full], ptr[full+1]) if win[m])}")
    Nmask = g != 0
    for w in range(1, 6):
        print(f"  N-positions with exactly {w} winning move(s): {(Nmask & (nwin == w)).sum()}")
    print(f"  N-positions with >= 6 winning moves: {(Nmask & (nwin >= 6)).sum()}")


if __name__ == "__main__":
    main()
