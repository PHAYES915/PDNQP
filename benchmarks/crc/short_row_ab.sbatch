#!/bin/bash
#SBATCH --clusters=gpu
#SBATCH --partition=a100_nvlink
#SBATCH --qos=gpu-a100_nvlink-s
#SBATCH --account=ohinder
#SBATCH --constraint=80g
#SBATCH --job-name=pdnqp-short-row-ab-v1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=short-row-%j.out
set -euo pipefail
if ! type module >/dev/null 2>&1; then source /etc/profile.d/lmod.sh; fi
module purge
module load python/ondemand-jupyter-python3.11 cuda/12.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c SHA256SUMS
output="$PWD/results-$SLURM_JOB_ID"
mkdir "$output"
scratch=$(mktemp -d "${SLURM_SCRATCH:-/scratch/slurm-$SLURM_JOB_ID}/pdnqp-short-row.XXXXXX")
mkdir "$scratch/src"
tar -xzf ../short-row-spmv-check-v2.tgz -C "$scratch/src"
module list
nvidia-smi
exec srun --ntasks=1 --cpu-bind=cores python3 -u short_row_ab.py "$scratch/src" \
    ../a100-convergence-v1/benchmarks ../cutest107-crc-fixed-equalities-v1/benchmark-data "$output" "$scratch"
