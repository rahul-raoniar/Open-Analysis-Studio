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

# Models with interactions. These take seconds.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend interactions > "$OUT/interactions-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/interactions-$method-$backend.csv"
  done
done
Rscript --vanilla validate_interactions.R data > reference/r_interactions.csv
"$PYTHON" validate_interactions.py data > reference/python_interactions.csv
"$PYTHON" compare.py reference/r_interactions.csv reference/python_interactions.csv "$@" || FAILED=1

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

# Zero-inflated counts with random intercepts. The R script runs one model at a time, so its models run side by side.
INFLATED="zip.schools.count zip.schools.zeros zip.schools.both zinb.schools.count zinb.schools.zeros zinb.schools.both zip.schools.plain"
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend inflated > "$OUT/inflated-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/inflated-$method-$backend.csv"
  done
done
JOBS=
for model in $INFLATED; do
  Rscript --vanilla validate_zero_inflated_groups.R data $model > "$OUT/r-$model.csv" & JOBS="$JOBS $!"
done
for job in $JOBS; do wait $job; done
for model in $INFLATED; do cat "$OUT/r-$model.csv"; done > reference/r_zero_inflated_groups.csv
"$PYTHON" validate_zero_inflated_groups.py data > reference/python_zero_inflated_groups.csv
"$PYTHON" compare.py reference/r_zero_inflated_groups.csv reference/python_zero_inflated_groups.csv "$@" || FAILED=1

# The same with random slopes.
INFLATED="zip.clinics.count zinb.clinics.count zip.clinics.zeros zinb.clinics.zeros zip.clinics.each zip.clinics.independent zip.clinics.three zinb.clinics.three"
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend inflated-slopes > "$OUT/inflated-slopes-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/inflated-slopes-$method-$backend.csv"
  done
done
JOBS=
for model in $INFLATED; do
  Rscript --vanilla validate_zero_inflated_slopes.R data $model > "$OUT/r-$model.csv" & JOBS="$JOBS $!"
done
for job in $JOBS; do wait $job; done
for model in $INFLATED; do cat "$OUT/r-$model.csv"; done > reference/r_zero_inflated_slopes.csv
"$PYTHON" validate_zero_inflated_slopes.py data > reference/python_zero_inflated_slopes.csv
"$PYTHON" compare.py reference/r_zero_inflated_slopes.csv reference/python_zero_inflated_slopes.csv "$@" || FAILED=1

# Conway-Maxwell-Poisson counts with random intercepts, then with random slopes.
for part in groups slopes; do
  if [ $part = groups ]; then
    ENGINE=cmp; CMP="cmp.workshops.boxes cmp.workshops.faults hcmp.workshops.boxes hcmp.workshops.faults"
  else
    ENGINE=cmp-slopes; CMP="cmp.kitchens.meals cmp.kitchens.spills cmp.kitchens.independent cmp.kitchens.slope hcmp.kitchens.meals cmp.kitchens.three"
  fi
  set --
  for method in newton bfgs; do
    for backend in accelerate swift; do
      "$BIN" data $method $backend $ENGINE > "$OUT/$ENGINE-$method-$backend.csv"
      set -- "$@" "$method-$backend=$OUT/$ENGINE-$method-$backend.csv"
    done
  done
  JOBS=
  for model in $CMP; do
    Rscript --vanilla validate_cmp_$part.R data $model > "$OUT/r-$model.csv" & JOBS="$JOBS $!"
  done
  for job in $JOBS; do wait $job; done
  for model in $CMP; do cat "$OUT/r-$model.csv"; done > reference/r_cmp_$part.csv
  "$PYTHON" validate_cmp_groups.py data $CMP > reference/python_cmp_$part.csv
  "$PYTHON" compare.py reference/r_cmp_$part.csv reference/python_cmp_$part.csv "$@" || FAILED=1
done

# Zero-inflated counts with random parameters. Both programs run one model at a time, so the models run side by side.
INFLATED="zip.clinics zinb.clinics zip.clinics.correlated zinb.clinics.correlated zip.clinics.bounded zip.clinics.single zinb.clinics.halton zinb.clinics.single zip.clinics.plain"
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend inflated-parameters > "$OUT/inflated-parameters-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/inflated-parameters-$method-$backend.csv"
  done
done
JOBS=
for model in $INFLATED; do
  Rscript --vanilla validate_random.R data $model > "$OUT/r-$model.csv" & JOBS="$JOBS $!"
done
for job in $JOBS; do wait $job; done
JOBS=
for model in $INFLATED; do
  "$PYTHON" validate_zero_inflated_parameters.py data $model > "$OUT/python-$model.csv" & JOBS="$JOBS $!"
done
for job in $JOBS; do wait $job; done
for model in $INFLATED; do cat "$OUT/r-$model.csv"; done > reference/r_zero_inflated_parameters.csv
for model in $INFLATED; do cat "$OUT/python-$model.csv"; done > reference/python_zero_inflated_parameters.csv
"$PYTHON" compare.py reference/r_zero_inflated_parameters.csv reference/python_zero_inflated_parameters.csv "$@" || FAILED=1

# Linear regression with random parameters. Both programs run one model at a time, so the models run side by side.
LINEAR="linear.routes linear.routes.correlated linear.routes.bounded linear.routes.category linear.trips linear.scores.six linear.scores.mixed"
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend linear-parameters > "$OUT/linear-parameters-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/linear-parameters-$method-$backend.csv"
  done
done
JOBS=
for model in $LINEAR; do
  Rscript --vanilla validate_random.R data $model > "$OUT/r-$model.csv" & JOBS="$JOBS $!"
done
for job in $JOBS; do wait $job; done
JOBS=
for model in $LINEAR; do
  "$PYTHON" validate_linear_parameters.py data $model > "$OUT/python-$model.csv" & JOBS="$JOBS $!"
done
for job in $JOBS; do wait $job; done
for model in $LINEAR; do cat "$OUT/r-$model.csv"; done > reference/r_linear_parameters.csv
for model in $LINEAR; do cat "$OUT/python-$model.csv"; done > reference/python_linear_parameters.csv
"$PYTHON" compare.py reference/r_linear_parameters.csv reference/python_linear_parameters.csv "$@" || FAILED=1

# CMP counts with random parameters. Both programs run one model at a time, so the models run side by side.
STEADY="cmp.meals.parameters cmp.meals.correlated cmp.spills.parameters hcmp.meals.parameters cmp.meals.bounded cmp.meals.lognormal cmp.meals.single cmp.spills.halton"
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend cmp-parameters > "$OUT/cmp-parameters-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/cmp-parameters-$method-$backend.csv"
  done
done
JOBS=
for model in $STEADY; do
  Rscript --vanilla validate_random.R data $model > "$OUT/r-$model.csv" & JOBS="$JOBS $!"
done
for job in $JOBS; do wait $job; done
JOBS=
for model in $STEADY; do
  "$PYTHON" validate_cmp_parameters.py data $model > "$OUT/python-$model.csv" & JOBS="$JOBS $!"
done
for job in $JOBS; do wait $job; done
for model in $STEADY; do cat "$OUT/r-$model.csv"; done > reference/r_cmp_parameters.csv
for model in $STEADY; do cat "$OUT/python-$model.csv"; done > reference/python_cmp_parameters.csv
"$PYTHON" compare.py reference/r_cmp_parameters.csv reference/python_cmp_parameters.csv "$@" || FAILED=1

# Negative binomial-Lindley counts with random effects and random parameters. The parts run side by side.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend lindley > "$OUT/lindley-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/lindley-$method-$backend.csv"
  done
done
Rscript --vanilla validate_slopes.R data lindley > "$OUT/r-lindley-1.csv" & JOBS=$!
Rscript --vanilla validate_random.R data lindley > "$OUT/r-lindley-2.csv" & JOBS="$JOBS $!"
"$PYTHON" validate_lindley.py data > reference/python_lindley.csv & JOBS="$JOBS $!"
for job in $JOBS; do wait $job; done
cat "$OUT/r-lindley-1.csv" "$OUT/r-lindley-2.csv" > reference/r_lindley.csv
"$PYTHON" compare.py reference/r_lindley.csv reference/python_lindley.csv "$@" || FAILED=1

# The Cox model with a random intercept.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend frailty > "$OUT/frailty-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/frailty-$method-$backend.csv"
  done
done
Rscript --vanilla validate_frailty.R data > reference/r_frailty.csv
"$PYTHON" validate_frailty.py data > reference/python_frailty.csv
"$PYTHON" compare.py reference/r_frailty.csv reference/python_frailty.csv "$@" || FAILED=1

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

# The time series models. These take less than a minute.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend series-models > "$OUT/series-models-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/series-models-$method-$backend.csv"
  done
done
Rscript --vanilla validate_series_models.R data > reference/r_series_models.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_series_models.py data > reference/python_series_models.csv
"$PYTHON" compare.py reference/r_series_models.csv reference/python_series_models.csv "$@" || FAILED=1

# Regressions of time series.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend dynamic-models > "$OUT/dynamic-models-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/dynamic-models-$method-$backend.csv"
  done
done
Rscript --vanilla validate_dynamic_models.R data > reference/r_dynamic_models.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_dynamic_models.py data > reference/python_dynamic_models.csv
"$PYTHON" compare.py reference/r_dynamic_models.csv reference/python_dynamic_models.csv "$@" || FAILED=1

# Interrupted time series. They use neither the optimizer nor the matrix library.
"$BIN" data interrupted > "$OUT/interrupted.csv"
Rscript --vanilla validate_interrupted.R data > reference/r_interrupted.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_interrupted.py data > reference/python_interrupted.csv
"$PYTHON" compare.py reference/r_interrupted.csv reference/python_interrupted.csv "engine=$OUT/interrupted.csv" || FAILED=1

# Difference-in-differences.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend before-after > "$OUT/before-after-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/before-after-$method-$backend.csv"
  done
done
Rscript --vanilla validate_before_after.R data > reference/r_before_after.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_before_after.py data > reference/python_before_after.csv
"$PYTHON" compare.py reference/r_before_after.csv reference/python_before_after.csv "$@" || FAILED=1

# Counts before and after, with a comparison group and by Empirical Bayes.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend count-studies > "$OUT/count-studies-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/count-studies-$method-$backend.csv"
  done
done
Rscript --vanilla validate_count_studies.R data > reference/r_count_studies.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_count_studies.py data > reference/python_count_studies.csv
"$PYTHON" compare.py reference/r_count_studies.csv reference/python_count_studies.csv "$@" || FAILED=1

# Models of volatility.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend volatility > "$OUT/volatility-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/volatility-$method-$backend.csv"
  done
done
Rscript --vanilla validate_volatility.R data > reference/r_volatility.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_volatility.py data > reference/python_volatility.csv
"$PYTHON" compare.py reference/r_volatility.csv reference/python_volatility.csv "$@" || FAILED=1

# Models of several series.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend systems > "$OUT/systems-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/systems-$method-$backend.csv"
  done
done
Rscript --vanilla validate_systems.R data > reference/r_systems.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_systems.py data > reference/python_systems.csv
"$PYTHON" compare.py reference/r_systems.csv reference/python_systems.csv "$@" || FAILED=1

# Structural models.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend structural > "$OUT/structural-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/structural-$method-$backend.csv"
  done
done
Rscript --vanilla validate_structural.R data > reference/r_structural.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_structural.py data > reference/python_structural.csv
"$PYTHON" compare.py reference/r_structural.csv reference/python_structural.csv "$@" || FAILED=1

# Models with regimes and models of counts.
set --
for method in newton bfgs; do
  for backend in accelerate swift; do
    "$BIN" data $method $backend regimes > "$OUT/regimes-$method-$backend.csv"
    set -- "$@" "$method-$backend=$OUT/regimes-$method-$backend.csv"
  done
done
Rscript --vanilla validate_regimes.R data > reference/r_regimes.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" validate_regimes.py data > reference/python_regimes.csv
"$PYTHON" compare.py reference/r_regimes.csv reference/python_regimes.csv "$@" || FAILED=1

# The numbers behind the plots, the distributions of one variable, and the hypothesis tests. These take seconds.
for part in plots distributions tests series; do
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
