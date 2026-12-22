#!/bin/bash -l
#SBATCH --job-name=knn-reduce-test
#SBATCH --partition=rome
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=knn-reduce-test-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"

source /mnt/apps/share/pds-data/sw/env.sh

srun ./build/test_knn_mpi_reduce
