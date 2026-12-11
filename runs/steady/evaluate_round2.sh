# Score the second round (3M-decision runs and the coverage-rule teacher) on training and held-out maps.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/Scripts/python
DIRS=""
for group in E1-D-3M E2-C-3M E3-BCcov E3-BCcovPPO; do
  RUNS=""; for s in 0 1 2 3 4; do RUNS="$RUNS --run-dir runs/steady/2026-12-10-$group-seed$s"; done
  for split in train heldout; do
    $PY -m evaluation.evaluate $RUNS --final-only --maps $split --output-dir runs/steady/eval-$group-$split > runs/steady/log-eval-$group-$split.txt 2>&1 &
    DIRS="$DIRS runs/steady/eval-$group-$split"
  done
done
wait
$PY -m evaluation.compare $DIRS
