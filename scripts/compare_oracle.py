"""Compare src/chomp_exact.py's solution with the authors' grundy.cpp on every position.

Usage: python scripts/compare_oracle.py SRC_DIR LIBGRUNDY ORACLE_NPZ
For each position of the stored solution, asks the compiled grundy.cpp for the Grundy value and the set of best moves
and counts mismatches with ours (both must be 0).
"""
import ctypes
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from bridge import Oracle  # noqa: E402

lib = ctypes.CDLL(sys.argv[2])
lib.grundy_value.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
lib.grundy_value.restype = ctypes.c_int
lib.find_best_moves.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_int), ctypes.c_int]
lib.find_best_moves.restype = ctypes.c_int
o = Oracle(sys.argv[3])
bad_g = bad_m = 0
out = (ctypes.c_int * 512)()
for i in range(o.n):
    flat = o.board(i).astype(np.int32).flatten()
    ptr = flat.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    g = lib.grundy_value(ptr, o.H, o.W)
    cnt = lib.find_best_moves(ptr, o.H, o.W, out, 256)
    best = sorted(out[2 * j] * o.W + out[2 * j + 1] for j in range(cnt))
    bad_g += int(g != o.grundy[i])
    bad_m += int(best != sorted(o.winning_actions(i)))
print(f"{o.H}x{o.W}: positions {o.n}, Grundy mismatches {bad_g}, best-move mismatches {bad_m}")
