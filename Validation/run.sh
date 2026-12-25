#!/bin/sh
# Runs the same data through R, Python and the app's engine, then compares them.
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
Rscript --vanilla validate.R data > reference/r.csv & R_JOB=$!
"$PYTHON" validate.py data > reference/python.csv & PYTHON_JOB=$!
swift build --package-path ../Engine -c release --product oas-validate >&2
BIN="$(swift build --package-path ../Engine -c release --show-bin-path)/oas-validate"
wait $R_JOB
wait $PYTHON_JOB
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend > "$OUT/$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/$method-$backend.csv"
  done
done
"$PYTHON" compare.py reference/r.csv reference/python.csv "$@"
