#!/bin/bash -l
#SBATCH --job-name=knn-p1-sift
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=knn-p1-sift1m-%j.out

set -e
cd "$SLURM_SUBMIT_DIR"
source /mnt/apps/share/pds-data/sw/env.sh

export MPIR_CVAR_ASYNC_PROGRESS=1
export OPENBLAS_NUM_THREADS=1

srun ./build/knn_mpi_part1 \
    /mnt/apps/share/pds-data/sift1m.mat \
    "$SCRATCH/knn-sift1m-part1.mat" \
    sift1m
