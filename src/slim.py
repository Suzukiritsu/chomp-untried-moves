"""Write the published form of a result file: every per-position record, the budgets and the search rule, but not the
network's outputs on all positions (logp, value), which are recomputed from the published checkpoint."""
import sys
import numpy as np

for src, dst in zip(sys.argv[1::2], sys.argv[2::2]):
    d = np.load(src)
    keep = {k: d[k] for k in d.files if k not in ("logp", "value")}
    if "first_play" not in keep:
        keep["first_play"] = np.array(0)
    np.savez_compressed(dst, **keep)
    print(dst, sorted(keep))
