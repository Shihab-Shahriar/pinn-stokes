#!/bin/bash
# H200 timing, Figure 10 panel (a): two-body pair-kernel throughput vs batch size -- analytic RPY, the published
# benchmark network (tcnn 3 x 64 -> 5), and the current two-body MLP (4 -> 32 -> 32 -> 10; tcnn and fp32 torch).
#   sbatch slurm/h200_v3/fig10a.sbatch      (from the repo root; see slurm/h200_v3/README.md)
#SBATCH --job-name=h200v3_fig10a
#SBATCH --account=hmakmm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --gres=gpu:h200:1
#SBATCH --constraint=amd24
#SBATCH --time=0:59:00
#SBATCH --output=slurm/logs/%x_%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
source slurm/h200_v3/env.sh
trap 'cp -f "slurm/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out" "$RUN_DIR/" 2>/dev/null || true' EXIT
write_manifest
echo "host $(hostname) job ${SLURM_JOB_ID} sha $(git rev-parse --short HEAD) raw data -> $RUN_DIR"
python benchmarks/figure10_components.py --panel left 2>&1 | tee "$RUN_DIR/fig10a.log"
cp data/fig10_pair_kernels.csv "$RUN_DIR/"
echo "finished $(date)"
