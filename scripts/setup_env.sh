#!/usr/bin/env bash
# Reproduce the CPU-only Python + MuJoCo Menagerie environment (Linux / WSL2 Ubuntu).
# Idempotent: safe to re-run in a clean directory or existing checkout.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/venvs/panda-bc-cpu}"
MENAGERIE="${MENAGERIE:-$HOME/third_party/mujoco_menagerie}"
MENAGERIE_COMMIT="$(tr -d '\r\n' < "$REPO_ROOT/configs/menagerie_commit.txt" 2>/dev/null || echo "")"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -d "$VENV" ]; then
  "$PYTHON_BIN" -m venv "$VENV"
fi

"$VENV/bin/pip" install --quiet --no-input --upgrade pip
# Install CPU-only PyTorch wheel explicitly so Linux never downloads multi-GB CUDA wheels.
"$VENV/bin/pip" install --quiet --no-input --index-url https://download.pytorch.org/whl/cpu "torch>=2.0"
"$VENV/bin/pip" install --quiet --no-input -r "$REPO_ROOT/requirements.txt"

# Menagerie is vendored outside the repo (gitignored) and pinned to one commit.
if [ ! -d "$MENAGERIE/.git" ]; then
  mkdir -p "$(dirname "$MENAGERIE")"
  git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie.git "$MENAGERIE"
fi
cd "$MENAGERIE"
git sparse-checkout set franka_emika_panda
if [ -n "$MENAGERIE_COMMIT" ]; then
  git fetch --depth 1 origin "$MENAGERIE_COMMIT" >/dev/null 2>&1 || true
  git checkout -q "$MENAGERIE_COMMIT" 2>/dev/null || echo "WARN: cannot check out $MENAGERIE_COMMIT, staying on $(git rev-parse --short HEAD)"
fi

echo "venv:      $VENV"
echo "menagerie: $MENAGERIE @ $(git rev-parse --short HEAD)"
echo "python:    $("$VENV/bin/python" -V)"
