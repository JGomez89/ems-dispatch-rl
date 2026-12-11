# E4 surge: the call rate doubles in episode hour 3 without warning. Paired results cover hours 3 and 4.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/Scripts/python
DIRS=""
for group in E1-D E2-C E3-BCcov E3-BCcovPPO; do
  RUNS=""; for s in 0 1 2 3 4; do RUNS="$RUNS --run-dir runs/steady/2026-12-10-$group-seed$s"; done
  for split in train heldout; do
    $PY -m evaluation.evaluate $RUNS --final-only --maps $split --surge-hour 3 --output-dir runs/steady/eval-surge-$group-$split > runs/steady/log-eval-surge-$group-$split.txt 2>&1 &
    DIRS="$DIRS runs/steady/eval-surge-$group-$split"
  done
done
wait
$PY -m evaluation.compare $DIRS
