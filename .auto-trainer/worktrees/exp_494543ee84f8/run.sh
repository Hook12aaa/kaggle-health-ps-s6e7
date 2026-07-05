#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

cd "$PROJECT_ROOT"
source .venv/bin/activate

python "$SCRIPT_DIR/preflight.py"
python "$SCRIPT_DIR/train.py"
python "$SCRIPT_DIR/eval.py"
