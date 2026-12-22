#!/bin/bash -l
#SBATCH --job-name=knn-progress-off
#SBATCH --partition=rome
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=knn-progress-off-%j.out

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
export MPIR_CVAR_ASYNC_PROGRESS=0
export OPENBLAS_NUM_THREADS=1

P="$SLURM_NTASKS"
C="$SLURM_CPUS_PER_TASK"

case "${P}x${C}" in
    64x2|128x1) ;;
    *)
        echo "ERROR: Invalid process configuration."
        exit 1
        ;;
esac

echo "===== PART 1 PROGRESS OFF ====="
echo "Job ID: $SLURM_JOB_ID"
echo "MPI processes: $P"
echo "CPUs per task: $C"
echo "Progress thread: $MPIR_CVAR_ASYNC_PROGRESS"
echo "Nodes: $SLURM_JOB_NODELIST"

srun -n "$P" ./build/knn_mpi_part1 \
    personal \
    "$SCRATCH/knn-progress-off-${P}-${SLURM_JOB_ID}.mat"

echo "===== EXPERIMENT COMPLETED ====="
