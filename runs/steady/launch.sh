# Steadier PPO settings for E1, E2 and E3 (BC then PPO), 5 seeds each.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/Scripts/python
HP="--steps 1000000 --n-envs 8 --n-steps 256 --batch-size 256 --learning-rate 1e-4 --entropy-coef 0"
for s in 0 1 2 3 4; do
  $PY -m agent.train --arm D --seed $s $HP --run-dir runs/steady/2026-12-10-E1-D-seed$s > runs/steady/log-E1-D-$s.txt 2>&1 &
  for a in A B C; do
    $PY -m agent.train --arm $a --seed $s $HP --run-dir runs/steady/2026-12-10-E2-$a-seed$s > runs/steady/log-E2-$a-$s.txt 2>&1 &
  done
  $PY -m agent.train --arm D --seed $s $HP --init-from runs/2026-12-09-E3-BC-seed$s --run-dir runs/steady/2026-12-10-E3-BCPPO-seed$s > runs/steady/log-E3-$s.txt 2>&1 &
done
wait
grep -l -iE "error|traceback" runs/steady/log-*.txt || echo "all runs finished cleanly"
