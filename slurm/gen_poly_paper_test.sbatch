#!/bin/bash
# Held-out set of the paper's unequal-sphere figure (src/poly/dataset.py --plan paper) on the HPCC H200 nodes:
# ratios 1-8, one protocol (P = 24, gap >= 0.1 small radii, n0 = 234), ten configurations per cell.
# One array task per ratio range, from the root of the checkout to run (home is short of space: use scratch):
#   sbatch --array=0-2 slurm/gen_poly_paper_test.sbatch        # 0: ratios 1-4, 1: ratio 6, 2: ratio 8
# Resumable: finished shards are skipped (a shard is two configurations), so an unfinished task is resubmitted
# as it is.  Ratio 8 needs the 14,976-node template: its pseudo-inverse is a 45k x 39k SVD (on the GPU here; hours
# on the CPU), and the cached templates of all thirteen radius classes take about 30 GB, so they go to scratch.
# The GPU is requested by type, with no feature constraint (--constraint=amd24 is rejected for longer jobs).
#SBATCH --job-name=polytest
#SBATCH --account=hmakmm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=3:59:00
#SBATCH --output=slurm/logs/%x_%A_%a.out
set -euo pipefail
source ~/warp_env.sh
cd "$SLURM_SUBMIT_DIR"
# warp_env.sh pins the home checkout on PYTHONPATH: this checkout has to come first
export PYTHONPATH="$(pwd -P):${PYTHONPATH:-}" PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1
export POLY_TEMPLATE_DIR=${POLY_TEMPLATE_DIR:-${SCRATCH:?set SCRATCH or POLY_TEMPLATE_DIR}/poly_templates}
export POLY_TEMPLATE_GPU_MAX_N=${POLY_TEMPLATE_GPU_MAX_N:-20000}
LO=(1 6 8)
HI=(4 6 8)
T=${SLURM_ARRAY_TASK_ID:-0}
ROUNDS=${ROUNDS:-5}             # two configurations per shard and round -> ten per cell
BUDGET=${BUDGET:-12600}         # seconds; no new shard is started after this
OUT=${OUT:-data/poly_paper_test}
echo "host $(hostname) job ${SLURM_JOB_ID:-?} task $T ratios ${LO[$T]}-${HI[$T]} rounds $ROUNDS budget ${BUDGET}s templates $POLY_TEMPLATE_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import src.poly.dataset as d; print('code:', d.__file__)"
python src/poly/dataset.py --plan paper --out "$OUT" --seed0 2026 --lam-min "${LO[$T]}" --lam-max "${HI[$T]}" \
    --max-rounds "$ROUNDS" --time-budget "$BUDGET" --mem-budget-gb 60
echo "task $T finished $(date): $(find "$OUT" -name 'shard_*.npz' | wc -l) shards under $OUT (235 when all three tasks are complete)"
