#!/bin/sh
# Runs the same data through R, Python and the app's engine, then compares them.
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
Rscript --vanilla validate.R data > reference/r.csv & R_JOB=$!
# One thread each, because validate.py runs its slow models side by side itself.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate.py data > reference/python.csv & PYTHON_JOB=$!
swift build --package-path ../Engine -c release --product oas-validate >&2
BIN="$(swift build --package-path ../Engine -c release --show-bin-path)/oas-validate"
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
JOBS=
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend > "$OUT/$method-$backend.csv" & JOBS="$JOBS $!"
    set -- "$@" "$method-$backend=$OUT/$method-$backend.csv"
  done
done
for job in $JOBS; do wait $job; done
wait $R_JOB
wait $PYTHON_JOB
"$PYTHON" compare.py reference/r.csv reference/python.csv "$@"
