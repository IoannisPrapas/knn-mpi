#!/bin/bash -l
#SBATCH --job-name=knn-scaling
#SBATCH --partition=rome
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --output=knn-scaling-%j.out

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

P="$SLURM_NTASKS"

case "$P" in
    8|16|32) ;;
    *)
        echo "ERROR: Expected 8, 16 or 32 MPI processes."
        exit 1
        ;;
esac

echo "===== PERSONAL STRONG SCALING ====="
echo "Job ID: $SLURM_JOB_ID"
echo "MPI processes: $P"
echo "CPUs per task: $SLURM_CPUS_PER_TASK"
echo "Nodes: $SLURM_JOB_NODELIST"

for PART in 1 2 3; do

    echo "===== PART $PART / P=$P ====="

    srun -n "$P" "./build/knn_mpi_part${PART}" \
        personal \
        "$SCRATCH/knn-scaling-p${P}-part${PART}-${SLURM_JOB_ID}.mat"

done

echo "===== SCALING COMPLETED ====="
