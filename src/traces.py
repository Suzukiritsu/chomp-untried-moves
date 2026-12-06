"""The paper's trace measures (Table 1 of arXiv:2607.08984), counted on the last iteration's self-play games.

For every arm and seed it reads runs/<arm>/seed_<s>/selfplay_<i>.npz for the last iteration i present: every position
the self-play reached, with its game, its ply, the move played and whether that move wins. A ply is labeled when its
position is winning (Grundy number not 0), and it follows the oracle when the move played wins. Per arm, pooled over
seeds as in the paper:
  Perfect    share of games with no labeled ply whose move loses;
  Match      share of labeled plies whose move wins, pooled over all labeled plies;
  Chain      mean over games of the longest run of consecutive labeled plies whose moves win;
  FirstFail  mean over the games that are not perfect of the first labeled ply whose move loses.
Per seed it also reports the first move of every game ("opening"), where the search starts from the full board.
These are the paper's definitions, applied to the training self-play of the networks after iteration 8 (root noise
and temperature as in training), not to separate evaluation games of the final checkpoints. Not pre-registered: added
on 5 Dec so that the arms can be compared on the paper's own measure. Writes results/traces.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bridge import Oracle  # noqa: E402

ARMS = ["vanilla", "azal", "a0gb", "parentq", "draw", "c4", "vanilla800", "parentq800"]


def last_selfplay(arm, seed, runs):
    found = None
    for i in range(10):
        p = Path(runs) / arm / f"seed_{seed}" / f"selfplay_{i}.npz"
        if p.exists():
            found = (i, p)
    return found


def game_measures(ply, labeled, wins):
    """One game: plies in any order; returns (perfect, n_labeled, n_match, chain, first_fail or None)."""
    order = np.argsort(ply, kind="stable")
    ply, labeled, wins = ply[order], labeled[order], wins[order]
    lab_wins = wins[labeled]
    chain = run = 0
    for w in lab_wins:
        run = run + 1 if w else 0
        chain = max(chain, run)
    fails = ply[labeled & ~wins]
    first_fail = int(fails[0]) if len(fails) else None
    return first_fail is None, int(labeled.sum()), int(lab_wins.sum()), chain, first_fail


def measures(games):
    """games: list of (ply, labeled, wins) arrays; returns the four pooled measures and the counts behind them."""
    rows = [game_measures(*g) for g in games]
    n_games = len(rows)
    perfect = sum(r[0] for r in rows)
    n_lab = sum(r[1] for r in rows)
    n_match = sum(r[2] for r in rows)
    chains = np.array([r[3] for r in rows], dtype=float)
    ff = np.array([r[4] for r in rows if r[4] is not None], dtype=float)
    return {
        "games": n_games, "perfect": perfect, "perfect_share": perfect / n_games if n_games else float("nan"),
        "labeled": n_lab, "match": n_match, "match_rate": n_match / n_lab if n_lab else float("nan"),
        "chain_mean": float(chains.mean()) if n_games else float("nan"),
        "chain_sd": float(chains.std(ddof=1)) if n_games > 1 else float("nan"),
        "first_fail_mean": float(ff.mean()) if len(ff) else float("nan"),
        "first_fail_sd": float(ff.std(ddof=1)) if len(ff) > 1 else float("nan"),
    }


def opening(d, n_win):
    """The first move of every game (ply 0): how often the move played wins, how often the search's most-visited move
    wins, how often the search never tried a winning move, in how many games it tried one and, among those, how often
    the best value it gave a winning move by the end of its search is below the best value of a losing move, and
    those best values (means over the games where each was tried)."""
    m = d["ply"] == 0
    t = m & (d["T_w"] >= 0)
    below = (d["q_w_end"][t] < d["q_other_end"][t]).mean() if t.any() else np.nan
    return {
        "games": int(m.sum()), "winning_moves_at_start": int(n_win[d["pos"][m][0]]),
        "games_winning_move_tried": int(t.sum()),
        "winning_valued_below_losing": float(below),
        "played_move_wins": float(d["action_is_win"][m].mean()), "top_move_wins": float(d["top_is_win"][m].mean()),
        "winning_move_never_tried": float((d["T_w"][m] < 0).mean()),
        "best_value_winning_move": float(np.nanmean(d["q_w_end"][m])),
        "best_value_losing_move": float(np.nanmean(d["q_other_end"][m])),
    }


def games_of(d, grundy):
    labeled_all = grundy[d["pos"]] != 0
    wins_all = d["action_is_win"].astype(bool)
    out = []
    for g in np.unique(d["game"]):
        m = d["game"] == g
        out.append((d["ply"][m], labeled_all[m], wins_all[m]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--oracle", default="data/chomp_9x10.npz")
    ap.add_argument("--out", default="results/traces.json")
    ap.add_argument("--arms", nargs="*", default=ARMS)
    a = ap.parse_args()
    o = Oracle(a.oracle)
    res = {"definition": __doc__.split("\n\n")[0], "arms": {}}
    for arm in a.arms:
        pooled, per_seed = [], {}
        for seed in range(3):
            f = last_selfplay(arm, seed, a.runs)
            if f is None:
                continue
            i, p = f
            d = dict(np.load(p))
            g = games_of(d, o.grundy)
            pooled += g
            per_seed[seed] = {"iteration": i, **measures(g), "opening": opening(d, o.n_win)}
        if per_seed:
            res["arms"][arm] = {"pooled": measures(pooled), "per_seed": per_seed}
            m = res["arms"][arm]["pooled"]
            print(f"{arm:11s} games {m['games']:4d}  perfect {m['perfect']:4d} ({m['perfect_share']:.3f})  "
                  f"match {m['match']}/{m['labeled']} ({m['match_rate']:.3f})  chain {m['chain_mean']:.2f}  "
                  f"first fail {m['first_fail_mean']:.2f}")
            for seed, r in per_seed.items():
                q = r["opening"]
                print(f"   seed {seed} opening: {q['winning_moves_at_start']} winning move(s); played wins "
                      f"{q['played_move_wins']:.3f}, top wins {q['top_move_wins']:.3f}, never tried "
                      f"{q['winning_move_never_tried']:.3f}, tried in {q['games_winning_move_tried']} games, "
                      f"valued below a losing move in {q['winning_valued_below_losing']:.3f} of them, "
                      f"best value win {q['best_value_winning_move']:.3f} "
                      f"vs lose {q['best_value_losing_move']:.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
