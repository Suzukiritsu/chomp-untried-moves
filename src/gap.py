"""The wall at the winning move's first try (README result 3), from the per-position scoring records.

For positions with exactly one winning move w that the search first tries at simulation T >= 2, the bound says the try
happens once C p sqrt(T) reaches the wall: the best value tried so far, q, under the paper's rule (untried = loss), and
q - f under the parent-value rule (f = the position's own value at simulation T). This prints, per file, the median and
quartiles of that wall, and the share of first tries at which it is <= 0 (the case where the move is tried within 1/p
simulations). Writes results/gap.json. Not pre-registered (added 5 Dec).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import Oracle  # noqa: E402


def main():
    o = Oracle("data/chomp_9x10.npz")
    out = {}
    for f in sorted(Path("results/eval").glob("*_it9.npz")):
        d = dict(np.load(f))
        rule = int(d["first_play"]) if "first_play" in d else 0
        pos = d["pos"]
        one = o.n_win[pos] == 1
        T = d["T_w"].astype(float)
        m = one & (T >= 2) & np.isfinite(d["q_at_T"])
        q = d["q_at_T"][m].astype(float)
        if rule == 0:
            wall = q
        else:
            wall = q - d["f_at_T"][m].astype(float)
        qs = np.percentile(wall, [25, 50, 75]) if len(wall) else [np.nan] * 3
        out[f.stem] = {"rule": ["loss", "parent", "draw"][rule], "n": int(m.sum()),
                       "wall_q25": float(qs[0]), "wall_median": float(qs[1]), "wall_q75": float(qs[2]),
                       "share_wall_le_0": float((wall <= 0).mean()) if len(wall) else float("nan"),
                       "median_q": float(np.median(q)) if len(q) else float("nan")}
        r = out[f.stem]
        print(f.stem, r["rule"], "n", r["n"], "wall median", round(r["wall_median"], 3),
              "IQR", round(r["wall_q25"], 3), round(r["wall_q75"], 3), "share<=0", round(r["share_wall_le_0"], 3),
              "median q", round(r["median_q"], 3), flush=True)
    with open("results/gap.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
