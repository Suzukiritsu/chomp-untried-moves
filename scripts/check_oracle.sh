#!/bin/bash
# Check the exact solution (src/chomp_exact.py) against the authors' grundy.cpp on every position of 9x10 Chomp:
# Grundy values and sets of winning moves. grundy.cpp is compiled here from source; no shipped binary is run.
# Needs scripts/get_paper_code.sh and data/chomp_9x10.npz (src/chomp_exact.py 9 10 data/chomp_9x10.npz).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
case "$(uname)" in Darwin) ext=dylib ;; *) ext=so ;; esac
c++ -O2 -shared -fPIC -o "build/libgrundy.$ext" third_party/paper/grundy.cpp
"${PYTHON:-.venv/bin/python}" scripts/compare_oracle.py src "build/libgrundy.$ext" data/chomp_9x10.npz
