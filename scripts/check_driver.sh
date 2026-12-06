#!/bin/bash
# Check that src/train.py reproduces the authors' own training script bit-for-bit (vanilla and AZAL), on a small
# configuration: 2 residual blocks x 16 channels, 25 simulations, 2 iterations of 20 games, seed 7.
# Needs the full release (scripts/get_paper_code.sh leaves it in third_party/release/) and a C++ compiler for their
# grundy.cpp (AZAL); their shipped binary is not used. wandb is replaced by a no-op stub.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
W=work/check_driver; rm -rf $W; mkdir -p $W
(cd third_party/release && unzip -q -o release.zip "Chomp-Vanilla/*" "Chomp-Auxiliary/*" "experiment_utils/*")
for v in Vanilla Auxiliary; do
  cp -R third_party/release/Chomp-$v third_party/release/experiment_utils $W/ 2>/dev/null || true
  rm -f $W/Chomp-$v/src/libgrundy.dylib $W/Chomp-$v/src/libgrundy.so
  c++ -O3 -std=c++17 -shared -fPIC $W/Chomp-$v/src/grundy.cpp -o $W/Chomp-$v/src/libgrundy.so
  cp $W/Chomp-$v/src/libgrundy.so $W/Chomp-$v/src/libgrundy.dylib
  sed -i.bak "s/'num_resBlocks': 9,/'num_resBlocks': 2,/; s/'num_hidden': 128,/'num_hidden': 16,/; s/'num_iterations': 10,/'num_iterations': 2,/; s/'num_selfPlay_iterations': 700,/'num_selfPlay_iterations': 20,/; s/'num_parallel_games': 100,/'num_parallel_games': 10,/; s/'num_epochs': 4,/'num_epochs': 2,/" $W/Chomp-$v/src/config.py
  (cd $W/Chomp-$v/src && PYTHONPATH="$OLDPWD/scripts/stubs" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     "$OLDPWD/$PY" main.py --seed 7 --num-searches 25 --wandb-mode disabled --outdir ../../theirs_$v > /dev/null 2>&1)
done
[ -f data/chomp_9x10.npz ] || $PY src/chomp_exact.py 9 10 data/chomp_9x10.npz > /dev/null
for v in vanilla azal; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY src/train.py --paper-src third_party/paper --oracle data/chomp_9x10.npz \
    --variant $v --out $W/ours_$v --seed 7 --blocks 2 --hidden 16 --searches 25 --iterations 2 --games 20 \
    --parallel 10 --epochs 2 > /dev/null
done
$PY - << 'PYEOF'
import glob, torch
pairs = {"vanilla": "work/check_driver/theirs_Vanilla/Chomp/Vanilla/9x10/seed_7",
         "azal": "work/check_driver/theirs_Auxiliary/Chomp/AZAL/9x10/seed_7"}
ok = True
for v, d in pairs.items():
    for it in (0, 1):
        a = torch.load(glob.glob(f"{d}/model_{it}_*.pt")[0]); b = torch.load(f"work/check_driver/ours_{v}/model_{it}.pt")
        same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
        ok &= same
        print(f"{v} iteration {it}: identical checkpoints: {same}")
print("PASS" if ok else "FAIL")
PYEOF
