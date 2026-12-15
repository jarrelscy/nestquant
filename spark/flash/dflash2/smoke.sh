#!/usr/bin/env bash
# Run the DFlash2 smoke test against the local server (after recipe.py up and readiness).
# Reads VLLM_API_KEY from the environment; writes $NQ_FLASH_DATA/dflash2-runtime/smoke-*.json.
set -euo pipefail
exec python3 "$(dirname "${BASH_SOURCE[0]}")/recipe.py" smoke "$@"
