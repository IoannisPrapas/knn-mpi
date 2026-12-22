#!/bin/bash -l
#SBATCH --job-name=knn-val-sift-p2
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=2G
#SBATCH --time=00:20:00
#SBATCH --output=knn-sift1m-p2-validate-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"
source /mnt/apps/share/pds-data/sw/env.sh

srun -n 1 ./build/check_knn_sample \
    /mnt/apps/share/pds-data/sift1m.mat \
    "$SCRATCH/knn-sift1m-part2.mat"
