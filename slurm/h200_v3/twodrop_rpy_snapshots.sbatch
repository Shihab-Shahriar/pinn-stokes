#!/bin/bash
# Plain-RPY control of the Fig 14 two-drop run (paper figs/img_drop_1m.pdf): same clouds
# (seed 0), same Euler steps, snapshots with velocities every 0.1 to t = 1.0, but the
# operator is RPY throughout (two_suspensions_1M.py --near-op rpy). Its RPY pair path
# is unchunked (~28 GB at N=1M), which is why this runs here and not on the laptop.
# Eager, like the laptop moments-v3 run it is compared with (benchmarks/two_drop_film.py).
#   sbatch slurm/h200_v3/twodrop_rpy_snapshots.sbatch      (from the repo root)
#SBATCH --job-name=h200v3_twodrop_rpy
#SBATCH --account=hmakmm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --constraint=amd24
#SBATCH --time=2:59:00
#SBATCH --output=slurm/logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source slurm/h200_v3/env.sh
export TORCH_COMPILE_DISABLE=1
trap 'cp -f "slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out" "$RUN_DIR/" 2>/dev/null || true' EXIT
write_manifest
test -f "$WIDEBVH_BUILD_DIR/libwidebvh_nemo_f32l${NEMO_FAR_FP32_LEVEL}.so"
# ~1.2 GB of ASCII VTK per run: keep the snapshots on scratch, not in home.
OUT=${FIG14_OUT:-/mnt/scratch/khanmd/fig14_rpy}
echo "host $(hostname) job ${SLURM_JOB_ID} sha $(git rev-parse --short HEAD) raw data -> $RUN_DIR, snapshots -> $OUT"
python benchmarks/two_suspensions_1M.py --near-op rpy --fp32-level "$NEMO_FAR_FP32_LEVEL" \
    --snapshots --t-final 1.0 --out-dir "$OUT/" 2>&1 | tee "$RUN_DIR/twodrop_rpy_snapshots.log"
echo "finished $(date)"
