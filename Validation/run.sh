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
FAILED=0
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
"$PYTHON" compare.py reference/r.csv reference/python.csv "$@" || FAILED=1

# Models with random slopes take about half an hour in R, so they run after the others.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend slopes > "$OUT/slopes-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/slopes-$method-$backend.csv"
  done
done
Rscript --vanilla validate_slopes.R data > reference/r_slopes.csv
Rscript --vanilla validate_linear_slopes.R data >> reference/r_slopes.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_slopes.py data > reference/python_slopes.csv
OPENBLAS_NUM_THREADS=1 "$PYTHON" validate_linear_slopes.py data >> reference/python_slopes.csv
"$PYTHON" compare.py reference/r_slopes.csv reference/python_slopes.csv "$@" || FAILED=1

# Models with random parameters take about half an hour more.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend random > "$OUT/random-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/random-$method-$backend.csv"
  done
done
Rscript --vanilla validate_random.R data > reference/r_random.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_random.py data > reference/python_random.csv
"$PYTHON" compare.py reference/r_random.csv reference/python_random.csv "$@" || FAILED=1

# Correlated random parameters. The R and Python scripts share the cores themselves.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend correlated > "$OUT/correlated-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/correlated-$method-$backend.csv"
  done
done
Rscript --vanilla validate_random.R data correlated > reference/r_correlated.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_random.py data correlated > reference/python_correlated.csv
"$PYTHON" compare.py reference/r_correlated.csv reference/python_correlated.csv "$@" || FAILED=1

# The multinomial logit with random parameters.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend multinomial > "$OUT/multinomial-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/multinomial-$method-$backend.csv"
  done
done
Rscript --vanilla validate_multinomial.R data > reference/r_multinomial.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_multinomial.py data > reference/python_multinomial.csv
"$PYTHON" compare.py reference/r_multinomial.csv reference/python_multinomial.csv "$@" || FAILED=1

# The multinomial logit with random intercepts and slopes by group.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend groups > "$OUT/groups-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/groups-$method-$backend.csv"
  done
done
Rscript --vanilla validate_multinomial_groups.R data > reference/r_multinomial_groups.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_multinomial_groups.py data > reference/python_multinomial_groups.csv
"$PYTHON" compare.py reference/r_multinomial_groups.csv reference/python_multinomial_groups.csv "$@" || FAILED=1

# The multinomial probit with random parameters and with groups. The ordinary one is in the first part.
PROBIT="probit.mode probit.mode.correlated probit.mode.correlated.lognormal probit.mode.bounded probit.road"
PROBIT_GROUPS="probit.groups probit.groups.one probit.groups.slopes probit.groups.category probit.groups.four"
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend probit > "$OUT/probit-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/probit-$method-$backend.csv"
  done
done
Rscript --vanilla validate_multinomial.R data $PROBIT probit.paid > reference/r_multinomial_probit.csv
Rscript --vanilla validate_multinomial_groups.R data $PROBIT_GROUPS >> reference/r_multinomial_probit.csv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON" validate_multinomial.py data $PROBIT > reference/python_multinomial_probit.csv
"$PYTHON" validate_placed.py data probit.paid >> reference/python_multinomial_probit.csv
"$PYTHON" validate_multinomial_groups.py data $PROBIT_GROUPS >> reference/python_multinomial_probit.csv
"$PYTHON" compare.py reference/r_multinomial_probit.csv reference/python_multinomial_probit.csv "$@" || FAILED=1

# Draws placed around each unit, with more than five random parameters.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend placed > "$OUT/placed-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/placed-$method-$backend.csv"
  done
done
Rscript --vanilla validate_random.R data placed > reference/r_placed.csv
Rscript --vanilla validate_multinomial.R data paid.six >> reference/r_placed.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_placed.py data > reference/python_placed.csv
"$PYTHON" compare.py reference/r_placed.csv reference/python_placed.csv "$@" || FAILED=1

# The numbers behind the plots, and the hypothesis tests. These take seconds.
for part in plots tests series; do
  set --
  for backend in accelerate swift; do
    "$BIN" data newton $backend $part > "$OUT/$part-$backend.csv"
    set -- "$@" "$backend=$OUT/$part-$backend.csv"
  done
  Rscript --vanilla validate_$part.R data > reference/r_$part.csv
  "$PYTHON" validate_$part.py data > reference/python_$part.csv
  "$PYTHON" compare.py reference/r_$part.csv reference/python_$part.csv "$@" || FAILED=1
done
exit $FAILED
