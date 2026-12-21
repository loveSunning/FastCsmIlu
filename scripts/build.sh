#!/usr/bin/env bash
set -euo pipefail
cd -P -- "$(dirname -- "$0")/.."

# On foreign-owned bind mounts, let setuptools_scm fall back to MANIFEST.in
# when Git refuses discovery. The package version is static in pyproject.toml.
if [[ -e .git && ( ! -O . || ! -O .git ) ]]; then
    export SETUPTOOLS_SCM_IGNORE_DUBIOUS_OWNER=1
fi

export FASTCSMILU_BUILD="${1:-corex}"
if [[ "$FASTCSMILU_BUILD" == corex ]]; then
    : "${COREX_ARCH:?Set COREX_ARCH to ivcore11 or ivcore30}"
fi
python -m pip wheel --no-build-isolation --no-deps . -w "dist/$FASTCSMILU_BUILD"
