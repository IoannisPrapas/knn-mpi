#!/bin/bash -l
#SBATCH --job-name=knn-p2-test
#SBATCH --partition=rome
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=knn-p2-test-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"

source /mnt/apps/share/pds-data/sw/env.sh

export MPIR_CVAR_ASYNC_PROGRESS=1
export OPENBLAS_NUM_THREADS=1

srun ./build/knn_mpi_part2 \
    "$SCRATCH/knn-small-build-test.mat" \
    "$SCRATCH/knn-small-part2-result.mat" \
    test
