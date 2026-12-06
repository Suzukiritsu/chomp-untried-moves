"""Merge shard files written by evaluate.py (same checkpoint, disjoint positions) into one result file."""
import sys
import numpy as np

PER_POSITION = ["pos", "top", "top_is_win", "T_w", "q_at_T", "w_first", "f_at_T", "n_w", "n_visited",
                "q_other_end", "q_w_end"]


def main():
    out, parts = sys.argv[1], sys.argv[2:]
    ds = [np.load(p) for p in parts]
    for d in ds[1:]:
        assert np.array_equal(d["budgets"], ds[0]["budgets"])
        assert np.array_equal(d["logp"], ds[0]["logp"]) and np.array_equal(d["value"], ds[0]["value"])
    merged = {k: np.concatenate([d[k] for d in ds]) for k in PER_POSITION}
    order = np.argsort(merged["pos"], kind="stable")
    merged = {k: v[order] for k, v in merged.items()}
    assert len(np.unique(merged["pos"])) == len(merged["pos"])
    for d in ds[1:]:
        assert int(d["first_play"]) == int(ds[0]["first_play"])
    extra = {"C": ds[0]["C"]} if "C" in ds[0].files else {}
    np.savez_compressed(out, budgets=ds[0]["budgets"], logp=ds[0]["logp"], value=ds[0]["value"],
                        first_play=ds[0]["first_play"], **extra, **merged)
    print(out, len(merged["pos"]), "positions")


if __name__ == "__main__":
    main()
