#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export FASTCSMILU_BUILD="${1:-corex}"
if [[ "$FASTCSMILU_BUILD" == corex ]]; then
    : "${COREX_ARCH:?Set COREX_ARCH to ivcore11 or ivcore30}"
fi
python -m pip wheel --no-build-isolation --no-deps . -w "dist/$FASTCSMILU_BUILD"
