# Score the Dec 10 runs on training and held-out maps, then the paired comparison.
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/Scripts/python
E3=""; for s in 0 1 2 3 4; do E3="$E3 --run-dir runs/2026-12-09-E3-BC-seed$s --run-dir runs/steady/2026-12-10-E3-BCPPO-seed$s"; done
for split in train heldout; do
  $PY -m evaluation.evaluate --runs-root runs/steady --final-only --maps $split --output-dir runs/steady/eval-E1E2-$split > runs/steady/log-eval-E1E2-$split.txt 2>&1 &
  $PY -m evaluation.evaluate --runs-root runs --final-only --maps $split --output-dir runs/steady/eval-original-$split > runs/steady/log-eval-original-$split.txt 2>&1 &
  $PY -m evaluation.evaluate $E3 --final-only --maps $split --output-dir runs/steady/eval-E3-$split > runs/steady/log-eval-E3-$split.txt 2>&1 &
done
wait
$PY -m evaluation.compare runs/steady/eval-original-train runs/steady/eval-original-heldout runs/steady/eval-E1E2-train runs/steady/eval-E1E2-heldout runs/steady/eval-E3-train runs/steady/eval-E3-heldout
