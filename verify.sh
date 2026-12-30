#!/bin/bash
set -euo pipefail

# Refuse Python optimization flags
if [ "${PYTHONOPTIMIZE:-}" != "" ] && [ "${PYTHONOPTIMIZE:-}" != "0" ]; then
  echo "ERROR: PYTHONOPTIMIZE is forbidden" >&2
  exit 2
fi

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== [1/7] Theorem provers T1-T5 ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py

echo "=== [2/7] Dynamic literature audit ==="
if [ -f scripts/audit_literature.py ]; then
  python3 -B scripts/audit_literature.py
fi

echo "=== [3/7] Zero-warning ISO C++17 cross-check ==="
mkdir -p build
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/verify_pc1550.cpp -o build/verify_pc1550
./build/verify_pc1550 > data/cpp_out.json
python3 -B scripts/compare_cpp.py
rm -rf build

echo "=== [4/7] Manifest SHA-256 verification ==="
python3 -B scripts/check_manifest.py verify

echo "=== [5/7] Adversarial tamper suite ==="
python3 -B tests/test_tamper.py

echo "=== [6/7] Verify -O and PYTHONOPTIMIZE=1 refused with exit 2 ==="
set +e
python3 -O scripts/prove_theorem_1.py >/dev/null 2>&1; RC1=$?
PYTHONOPTIMIZE=1 python3 scripts/prove_theorem_1.py >/dev/null 2>&1; RC2=$?
set -e
if [ "$RC1" -ne 2 ] || [ "$RC2" -ne 2 ]; then
  echo "ERROR: expected exit 2 under -O ($RC1) and PYTHONOPTIMIZE=1 ($RC2)" >&2
  exit 1
fi
echo "Guardrail exit codes: -O=$RC1 PYTHONOPTIMIZE=1=$RC2"

echo "=== [7/7] Bytecode and leak hygiene ==="
PYC_COUNT=$(find . -path ./.git -prune -o \( -name '*.pyc' -o -name '*.pyo' -o -name '__pycache__' \) -print | wc -l)
echo "PYC_COUNT=$PYC_COUNT"
if [ "$PYC_COUNT" -ne 0 ]; then
  echo "ERROR: bytecode artifacts found" >&2
  exit 1
fi
LEAK_HITS=$(grep -rnE '/pscratch|/global/homes|xhuang6|@users\.noreply' --exclude-dir=.git --exclude='verify.sh' . | wc -l || true)
echo "LEAK_HITS=$LEAK_HITS"
if [ "$LEAK_HITS" -ne 0 ]; then
  echo "ERROR: path/identity leak found" >&2
  exit 1
fi
echo "VERIFY_ALL=PASS"
