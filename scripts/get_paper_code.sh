#!/bin/bash
# Download the authors' release of arXiv:2607.08984 and keep, in third_party/paper/, the three files this repository
# imports (Chomp-Vanilla/src/chomp.py, mcts.py, resnet.py) and grundy.cpp, which scripts/check_oracle.sh compiles
# from source. Nothing else from the release is run.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party/release third_party/paper
curl -sSL -o third_party/release/release.zip \
  "https://anonymous.4open.science/api/repo/AlphaZero-Auxiliary-Loss-F74E/zip"
(cd third_party/release && unzip -q -o release.zip "Chomp-Vanilla/src/*.py" "Chomp-Vanilla/src/grundy.cpp")
cp third_party/release/Chomp-Vanilla/src/{chomp.py,mcts.py,resnet.py,grundy.cpp} third_party/paper/
# The site builds the zip on request, so the zip's checksum changes; the three files should have these md5 sums:
#   chomp.py 78617c61d8cf92fca07593a12e0a3e29  mcts.py 5ce9a58a3ff68b577cc1f3641f0636a1  resnet.py 8b89a8f79b7834623cbe0303428ea6b8
#   grundy.cpp 2026c3c823638f42a99055e3175b7262 (used only by scripts/check_oracle.sh)
(md5sum third_party/paper/*.py third_party/paper/grundy.cpp 2>/dev/null || md5 -r third_party/paper/*.py third_party/paper/grundy.cpp)
