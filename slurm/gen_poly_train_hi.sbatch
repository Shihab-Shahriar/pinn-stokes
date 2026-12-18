#!/bin/bash
# Many-body training configurations of unequal spheres at ratios 4, 6 and 8 (src/poly/dataset.py --plan train_hi)
# on the HPCC H200 nodes: the laptop's training plan stops at ratio 4, and ratios above it need the large templates
# (see slurm/gen_poly_paper_test.sbatch for the template cache and its memory).  From the root of the checkout to
# run, with the bulk on scratch:
#   sbatch slurm/gen_poly_train_hi.sbatch
# Resumable: finished shards are skipped, so an unfinished job is resubmitted as it is.  Seed 61208 keeps the
# configurations distinct from the held-out paper set (seed 2026).
#SBATCH --job-name=polytrainhi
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
ROUNDS=${ROUNDS:-3}
BUDGET=${BUDGET:-12600}         # seconds; no new shard is started after this
OUT=${OUT:-data/poly_v1_hi_train}
echo "host $(hostname) job ${SLURM_JOB_ID:-?} ratios 4-8 rounds $ROUNDS budget ${BUDGET}s templates $POLY_TEMPLATE_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import src.poly.dataset as d; print('code:', d.__file__)"
python src/poly/dataset.py --plan train_hi --out "$OUT" --seed0 61208 --lam-min 4 --lam-max 8 \
    --max-rounds "$ROUNDS" --time-budget "$BUDGET" --mem-budget-gb 60
echo "finished $(date): $(find "$OUT" -name 'shard_*.npz' | wc -l) shards under $OUT"
