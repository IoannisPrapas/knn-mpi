#!/bin/bash -l
#SBATCH --job-name=knn-overlap
#SBATCH --partition=rome
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=knn-overlap-personal-%j.out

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
export OPENBLAS_NUM_THREADS=1

P="$SLURM_NTASKS"
C="$SLURM_CPUS_PER_TASK"
THREAD="${1:-}"

case "${P}x${C}x${THREAD}" in
    64x2x1|64x2x0|128x1x0) ;;
    *)
        echo "ERROR: Invalid benchmark configuration."
        exit 1
        ;;
esac

export MPIR_CVAR_ASYNC_PROGRESS="$THREAD"

echo "===== COMMUNICATION OVERLAP ====="
echo "Job ID: $SLURM_JOB_ID"
echo "MPI processes: $P"
echo "CPUs per task: $C"
echo "Progress thread: $THREAD"
echo "Nodes: $SLURM_JOB_NODELIST"

for MODE in compute comm combined; do

    echo "===== MODE: $MODE ====="

    export KNN_BENCH_MODE="$MODE"

    OUTPUT="$SCRATCH/knn-overlap-personal-${MODE}-${SLURM_JOB_ID}.mat"

    srun -n "$P" ./build/knn_overlap \
        personal \
        "$OUTPUT"

done

echo "===== OVERLAP EXPERIMENT COMPLETED ====="
