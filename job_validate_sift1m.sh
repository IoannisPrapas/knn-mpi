#!/bin/bash -l
#SBATCH --job-name=knn-val-sift
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:30:00
#SBATCH --output=knn-sift1m-validate-%j.out

set -e
cd "$SLURM_SUBMIT_DIR"
source /mnt/apps/share/pds-data/sw/env.sh

for part in 1 2 3; do
    echo "===== VALIDATING PART $part ====="
    srun -n 1 ./build/check_knn_sample \
        /mnt/apps/share/pds-data/sift1m.mat \
        "$SCRATCH/knn-sift1m-part${part}.mat"
done
