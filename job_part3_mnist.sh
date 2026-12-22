#!/bin/bash -l
#SBATCH --job-name=knn-p3-mnist
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=knn-p3-mnist-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"

source /mnt/apps/share/pds-data/sw/env.sh

export MPIR_CVAR_ASYNC_PROGRESS=1
export OPENBLAS_NUM_THREADS=1

srun ./build/knn_mpi_part3 \
    /mnt/apps/share/pds-data/mnist.mat \
    "$SCRATCH/knn-mnist-part3.mat" \
    mnist
