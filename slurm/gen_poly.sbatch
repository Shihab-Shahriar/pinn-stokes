#!/bin/bash
# Unequal-sphere MFS datasets on the HPCC H200 nodes (src/poly/dataset.py), one plan and ratio range per job.
# From the root of the checkout to run (home is short of space: use scratch):
#   PLAN=train_big LAM_MIN=8 LAM_MAX=8 ROUNDS=0:1 OUT=data/poly_v2_train SEED0=71219 sbatch --export=ALL slurm/gen_poly.sbatch
#   PLAN=paper200  LAM_MIN=1 LAM_MAX=4 ROUNDS=0:5 OUT=data/poly_n200_test SEED0=2027 sbatch --export=ALL slurm/gen_poly.sbatch
# Jobs on the same plan take disjoint ROUNDS (a:b) or disjoint ratio ranges.  Resumable: finished shards are
# skipped, so an unfinished job is resubmitted as it is.  The template cache (27 GB up to ratio 8) is on scratch.
# The GPU is requested by type, with no feature constraint (--constraint=amd24 is rejected for longer jobs).
#SBATCH --job-name=polygen
#SBATCH --account=hmakmm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=3:59:00
#SBATCH --output=slurm/logs/%x_%j.out
set -euo pipefail
source ~/warp_env.sh
cd "$SLURM_SUBMIT_DIR"
# warp_env.sh pins the home checkout on PYTHONPATH: this checkout has to come first
export PYTHONPATH="$(pwd -P):${PYTHONPATH:-}" PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1
export POLY_TEMPLATE_DIR=${POLY_TEMPLATE_DIR:-${SCRATCH:?set SCRATCH or POLY_TEMPLATE_DIR}/poly_templates}
export POLY_TEMPLATE_GPU_MAX_N=${POLY_TEMPLATE_GPU_MAX_N:-20000}
: "${PLAN:?}" "${LAM_MIN:?}" "${LAM_MAX:?}" "${ROUNDS:?}" "${OUT:?}" "${SEED0:?}"
BUDGET=${BUDGET:-11400}         # seconds; no new shard is started after this (the largest solve takes ~30 min)
MEM=${MEM:-60}
echo "host $(hostname) job ${SLURM_JOB_ID:-?} plan $PLAN ratios $LAM_MIN-$LAM_MAX rounds $ROUNDS budget ${BUDGET}s -> $OUT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import src.poly.dataset as d; print('code:', d.__file__)"
python src/poly/dataset.py --plan "$PLAN" --out "$OUT" --seed0 "$SEED0" --lam-min "$LAM_MIN" --lam-max "$LAM_MAX" \
    --rounds "$ROUNDS" --time-budget "$BUDGET" --mem-budget-gb "$MEM" ${ONLY:+--only "$ONLY"} ${EXTRA:-}
echo "finished $(date): $(find "$OUT" -name 'shard_*.npz' | wc -l) shards under $OUT"
