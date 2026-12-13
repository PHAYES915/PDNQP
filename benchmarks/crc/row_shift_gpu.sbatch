#!/bin/bash
#SBATCH --clusters=gpu
#SBATCH --partition=a100_nvlink
#SBATCH --qos=gpu-a100_nvlink-s
#SBATCH --constraint=80g
#SBATCH --job-name=pdnqp-row-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=row-%j.out
#SBATCH --error=row-%j.err
set -euo pipefail
umask 077
trap 'echo "END code=$? elapsed=${SECONDS}s $(date -Is)"' EXIT
echo "BEGIN $SLURM_JOB_ID $SLURM_JOB_ACCOUNT $SLURM_JOB_PARTITION $SLURMD_NODENAME $(date -Is)"
if ! type module >/dev/null 2>&1; then source /etc/profile.d/lmod.sh; fi
module purge
module load python/ondemand-jupyter-python3.11 cuda/12.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
module list
sha256sum --quiet -c SHA256SUMS
sha256sum SHA256SUMS
free -h
# Clear the task launcher's inherited signal mask in the worker before CMake.
srun --ntasks=1 --cpus-per-task=4 --cpu-bind=cores python3 -u benchmarks/crc/row_shift_worker.py "${1:-paired}"
timeout 12 crc-job-stats </dev/null || echo "Use sacct for terminal accounting"
