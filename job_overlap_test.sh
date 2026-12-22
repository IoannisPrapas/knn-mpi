#!/bin/bash -l
#SBATCH --job-name=knn-overlap-test
#SBATCH --partition=batch
#SBATCH --ntasks=5
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=knn-overlap-test-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"
source /mnt/apps/share/pds-data/sw/env.sh

export MPIR_CVAR_ASYNC_PROGRESS=1
export OPENBLAS_NUM_THREADS=1

INPUT="$SCRATCH/knn-small-build-test.mat"

for MODE in compute comm combined; do

    echo "===== MODE: $MODE ====="

    export KNN_BENCH_MODE="$MODE"

    OUTPUT="$SCRATCH/knn-overlap-${MODE}-${SLURM_JOB_ID}.mat"

    srun -n 5 ./build/knn_overlap \
        "$INPUT" \
        "$OUTPUT" \
        test

    if [[ "$MODE" != "comm" ]]; then

        echo "===== VALIDATING $MODE ====="

        srun -n 1 ./build/check_knn_output \
            "$INPUT" \
            "$OUTPUT"

    else

        if [[ -e "$OUTPUT" ]]; then
            echo "ERROR: Unexpected communication-only output."
            exit 1
        fi

        echo "PASS: Communication-only mode completed."

    fi

done

echo "ALL OVERLAP TESTS PASSED"
