# Rewards D and C trained 3x longer (3M decisions) with the steadier settings, 5 seeds each.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/Scripts/python
HP="--steps 3000000 --n-envs 8 --n-steps 256 --batch-size 256 --learning-rate 1e-4 --entropy-coef 0"
for s in 0 1 2 3 4; do
  $PY -m agent.train --arm D --seed $s $HP --run-dir runs/steady/2026-12-10-E1-D-3M-seed$s > runs/steady/log-E1-D-3M-$s.txt 2>&1 &
  $PY -m agent.train --arm C --seed $s $HP --run-dir runs/steady/2026-12-10-E2-C-3M-seed$s > runs/steady/log-E2-C-3M-$s.txt 2>&1 &
done
wait
grep -l -iE "error|traceback" runs/steady/log-*3M*.txt || echo "all long runs finished cleanly"
