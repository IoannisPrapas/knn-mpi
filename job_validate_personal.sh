#!/bin/bash -l
#SBATCH --job-name=knn-val-personal
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH --output=knn-personal-validate-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"
source /mnt/apps/share/pds-data/sw/env.sh

PART="${1:-}"

if [[ ! "$PART" =~ ^[123]$ ]]; then
    echo "Usage: sbatch job_validate_personal.sh <1|2|3>"
    exit 1
fi

AEM_FILE="$HOME/.knn_aem"

if [[ ! -r "$AEM_FILE" ]]; then
    echo "ERROR: AEM file unavailable."
    exit 1
fi

KNN_AEM=$(tr -d '\r\n' < "$AEM_FILE")

if [[ ! "$KNN_AEM" =~ ^[0-9]+$ ]]; then
    echo "ERROR: Invalid AEM configuration."
    exit 1
fi

export KNN_AEM
export OPENBLAS_NUM_THREADS=1

srun -n 1 ./build/check_knn_sample \
    personal \
    "$SCRATCH/knn-personal-part${PART}.mat"
