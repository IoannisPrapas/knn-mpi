#!/bin/bash -l
#SBATCH --job-name=knn-p3-repeat
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:30:00
#SBATCH --array=2-5%1
#SBATCH --output=knn-p3-repeat-%A-%a.out

set -e

cd "$SLURM_SUBMIT_DIR"
source /mnt/apps/share/pds-data/sw/env.sh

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
export MPIR_CVAR_ASYNC_PROGRESS=1
export OPENBLAS_NUM_THREADS=1

echo "Repetition: $SLURM_ARRAY_TASK_ID"

srun ./build/knn_mpi_part3 \
    personal \
    "$SCRATCH/knn-personal-p3-repeat-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}.mat"
