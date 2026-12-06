"""Counts per result file, in the format of PROBLEM.md Sec. 6 (results/summary.json)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import Oracle  # noqa: E402


def summarize(path, oracle):
    d = np.load(path)
    budgets = [int(b) for b in d["budgets"]]
    T = d["T_w"]
    w1 = oracle.n_win[d["pos"]] == 1
    out = {
        "n_positions": int(len(d["pos"])),
        "budgets": budgets,
        "top_win": [int(d["top_is_win"][:, b].sum()) for b in range(len(budgets))],
        "visited": [int(((T >= 1) & (T <= t)).sum()) for t in budgets],
        "n_w1": int(w1.sum()),
        "top_win_w1": [int(d["top_is_win"][w1, b].sum()) for b in range(len(budgets))],
        "visited_w1": [int(((T[w1] >= 1) & (T[w1] <= t)).sum()) for t in budgets],
    }
    return out


def main():
    oracle = Oracle(sys.argv[1])
    out_path = Path(sys.argv[2])
    files = sorted(Path(p) for p in sys.argv[3:])
    summary = {f.stem: summarize(f, oracle) for f in files}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(summary, fh, indent=1)
    for k, v in summary.items():
        print(k, v["n_positions"], "top_win", v["top_win"], "w1", v["n_w1"], v["top_win_w1"])


if __name__ == "__main__":
    main()
