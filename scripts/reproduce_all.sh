#!/usr/bin/env bash
# Single-command clean reproduction from scratch (fresh clone + fresh venv).
# Usage:
#   bash scripts/reproduce_all.sh
# Optional overrides: VENV=/tmp/v MENAGERIE=/tmp/m WORKERS=2 bash scripts/reproduce_all.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VENV="${VENV:-$REPO_ROOT/.venv}"
export MENAGERIE="${MENAGERIE:-$REPO_ROOT/.menagerie}"
WORKERS="${WORKERS:-2}"

T0="$(date +%s)"
echo "[1/4] Setting up clean CPU venv + pinned MuJoCo Menagerie Panda..."
bash "$REPO_ROOT/scripts/setup_env.sh"
T1="$(date +%s)"

PY="$VENV/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "[2/4] Running environment self-check..."
"$PY" "$REPO_ROOT/scripts/00_env_check.py" > /dev/null
T2="$(date +%s)"

echo "[3/4] Running pytest suite..."
"$VENV/bin/pytest" -v "$REPO_ROOT/tests/test_closed_loop.py"
T3="$(date +%s)"

echo "[4/4] Running cross-task deterministic smoke eval (pick_place + push_cube)..."
"$PY" "$REPO_ROOT/scripts/09_smoke_eval.py" --n-seeds 4 --workers "$WORKERS"
T4="$(date +%s)"

echo ""
echo "=== REPRODUCE_ALL PASS ==="
echo "setup_s=$((T1 - T0)) env_check_s=$((T2 - T1)) pytest_s=$((T3 - T2)) smoke_eval_s=$((T4 - T3)) total_s=$((T4 - T0))"
