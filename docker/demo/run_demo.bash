#!/usr/bin/env bash
# run_demo.bash [paper|exp1|cs|ga|summary|verify MODULE...|tests]; settings: CS_RUNS, GA_TRIALS, GA_JOBS, GA_FIRST_SEED, OUT_DIR
set -euo pipefail

PAPER=/opt/paper/timor-python
STUDY="$PAPER/user_study"
PY=/opt/venv-paper/bin/python
CS_RUNS="${CS_RUNS:-1}"
GA_TRIALS="${GA_TRIALS:-3}"
GA_JOBS="${GA_JOBS:-3}"
GA_FIRST_SEED="${GA_FIRST_SEED:-1}"
export OUT_DIR="${OUT_DIR:-/out}"

exp1() {
  echo "[demo] Experiment 1: models of the IMPROV module set"
  "$PY" /opt/demo/exp1_models.py "$PAPER/tutorials/experiment_one.ipynb" 2>&1 | tee "$OUT_DIR/exp1.log"
}

cs_once() {
  local start
  start=$(date +%s)
  "$PY" "$STUDY/brute_force_solution.py" > "$OUT_DIR/cs_$1.log" 2>&1
  echo $(($(date +%s) - start)) > "$OUT_DIR/cs_$1.seconds"
  grep -aB1 'New best cost' "$OUT_DIR/cs_$1.log" | tail -n 2
}

cs() {
  local run
  echo "[demo] Experiment 2: constrained search, $CS_RUNS run(s) in parallel"
  for run in $(seq 1 "$CS_RUNS"); do
    cs_once "$run" &
  done
  wait
}

ga() {
  echo "[demo] Experiment 2: genetic algorithm, $GA_TRIALS trials, $GA_JOBS at a time"
  seq "$GA_FIRST_SEED" $((GA_FIRST_SEED + GA_TRIALS - 1)) \
    | xargs -P "$GA_JOBS" -I{} sh -c "$PY /opt/demo/ga_trial.py $STUDY {} > $OUT_DIR/ga_{}.out 2>&1; tail -n 1 $OUT_DIR/ga_{}.out"
}

case "${1:-paper}" in
  paper) exp1; cs; ga; "$PY" /opt/demo/summary.py ;;
  exp1) exp1 ;;
  cs) cs ;;
  ga) ga ;;
  summary) "$PY" /opt/demo/summary.py ;;
  verify) shift; "$PY" /opt/demo/verify_solution.py "$STUDY" "$@" ;;
  tests) cd /opt/main/timor-python/src && /opt/venv-main/bin/python -m pytest -m "not imports and not full" ../tests ;;
  *) exec "$@" ;;
esac
