#!/bin/bash -l
#SBATCH --job-name=knn-val-p3
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:10:00
#SBATCH --output=knn-p3-validate-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"

source /mnt/apps/share/pds-data/sw/env.sh

srun -n 1 ./build/check_knn_sample \
    /mnt/apps/share/pds-data/mnist.mat \
    "$SCRATCH/knn-mnist-part3.mat"
