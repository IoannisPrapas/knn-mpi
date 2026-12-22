#!/bin/bash -l
#SBATCH --job-name=knn-p1-mnist
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=knn-p1-mnist-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"

source /mnt/apps/share/pds-data/sw/env.sh

export MPIR_CVAR_ASYNC_PROGRESS=1

srun ./build/knn_mpi_part1 \
    /mnt/apps/share/pds-data/mnist.mat \
    "$SCRATCH/knn-mnist-part1.mat" \
    mnist
