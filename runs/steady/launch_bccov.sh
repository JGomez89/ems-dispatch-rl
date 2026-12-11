# E3 with the coverage rule as teacher: copy it (BC), then 1M decisions of PPO with the steadier settings, 5 seeds.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=.venv/Scripts/python
BC="--teacher coverage-rule --label-smoothing 0.1 --decisions 400000 --actor-epochs 30 --min-accuracy 0.9"
HP="--steps 1000000 --n-envs 8 --n-steps 256 --batch-size 256 --learning-rate 1e-4 --entropy-coef 0"
for s in 0 1 2 3 4; do
  (
    [ -d runs/steady/2026-12-10-E3-BCcov-seed$s ] || $PY -m evaluation.behavior_clone $BC --seed $s --run-dir runs/steady/2026-12-10-E3-BCcov-seed$s
    OMP_NUM_THREADS=1 $PY -m agent.train --arm D --seed $s $HP --init-from runs/steady/2026-12-10-E3-BCcov-seed$s --run-dir runs/steady/2026-12-10-E3-BCcovPPO-seed$s
  ) > runs/steady/log-E3-BCcov-$s.txt 2>&1 &
done
wait
grep -l -iE "error|traceback" runs/steady/log-E3-BCcov-*.txt || echo "all coverage-teacher runs finished cleanly"
