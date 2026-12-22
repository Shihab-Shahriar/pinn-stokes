#!/bin/bash
# Unequal-sphere many-body models on an H200 node: caches (pair and diagonal residuals of the two-body net) from
# the datasets on scratch, then training.  The caches are tens of GB, more than the laptop holds.
# From the root of the checkout to run:
#   NAME=v2 sbatch --export=ALL slurm/train_poly.sbatch
# Optional: STAGE="cache train" (default both), SEEDS="0 1", MONO_STRIDE=3, DATA="data/poly_v1 ...",
# MONO=/path/to/multibody_v2, EPOCHS=100, TB=experiments/runs_poly/2b_L10_h32x2.
#SBATCH --job-name=polytrain
#SBATCH --account=hmakmm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=3:59:00
#SBATCH --output=slurm/logs/%x_%j.out
set -euo pipefail
source ~/warp_env.sh
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$(pwd -P):${PYTHONPATH:-}" PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1
: "${NAME:?}"
TB=${TB:-experiments/runs_poly/2b_L10_h32x2}
DATA=${DATA:-data/poly_v1 data/poly_v1_hi_train data/poly_v2_train}
MONO=${MONO:-/mnt/home/khanmd/pinn-stokes/data/multibody_v2}
MONO_STRIDE=${MONO_STRIDE:-3}
SEEDS=${SEEDS:-0 1}
EPOCHS=${EPOCHS:-100}
STAGE=${STAGE:-cache train}
C=data/poly_cache_${NAME}
echo "host $(hostname) job ${SLURM_JOB_ID:-?} name $NAME stage '$STAGE' data '$DATA' mono $MONO /$MONO_STRIDE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [[ " $STAGE " == *" cache "* ]]; then
    python experiments/poly/nbody_poly.py cache --data $DATA --two-body "$TB" --out ${C}_pair_poly.npz
    python experiments/poly/nbody_poly.py cache --data --mono-v2 "$MONO" --mono-stride "$MONO_STRIDE" --two-body "$TB" --out ${C}_pair_mono.npz
    python experiments/poly/diag_poly.py cache --data $DATA --two-body "$TB" --out ${C}_diag_poly.npz
    python experiments/poly/diag_poly.py cache --mono-v2 "$MONO" --mono-stride "$MONO_STRIDE" --two-body "$TB" --out ${C}_diag_mono.npz
fi
if [[ " $STAGE " == *" train "* ]]; then
    for s in $SEEDS; do
        python experiments/poly/nbody_poly.py train --cache ${C}_pair_poly.npz ${C}_pair_mono.npz --name ${NAME}_s$s --seed $s --epochs "$EPOCHS" ${TRAIN_ARGS:-}
    done
    python experiments/poly/diag_poly.py train --cache ${C}_diag_poly.npz ${C}_diag_mono.npz --name ${NAME} --epochs "$EPOCHS"
fi
echo "finished $(date)"
