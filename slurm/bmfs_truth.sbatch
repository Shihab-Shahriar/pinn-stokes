#!/bin/bash
#SBATCH --job-name=bmfs_truth
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --constraint=amd24
#SBATCH --account=hmakmm
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:59:00
#SBATCH --output=slurm/logs/%x_%j.out
# Exact fp64 (torch64) BatchedMFS re-solve of cached uniform truths (benchmarks/bmfs_uniform_truth.py), e.g.
#   sbatch slurm/bmfs_truth.sbatch --N 200 --phi 0.1 --seeds 123-132
# Run from the repo root; output in tmp/nbody_moments_truth_bmfs/.
source ~/warp_env.sh
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$(pwd -P):${PYTHONPATH:-}" TORCH_COMPILE_DISABLE=1
nvidia-smi --query-gpu=name --format=csv,noheader
python benchmarks/bmfs_uniform_truth.py --backend torch64 --mem-budget-gb 40 "$@"
