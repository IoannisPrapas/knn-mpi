#!/bin/bash -l
#SBATCH --job-name=knn-plots
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=512M
#SBATCH --time=00:05:00
#SBATCH --output=knn-plots-%j.out

set -e

cd "$SLURM_SUBMIT_DIR"

echo "===== PYTHON VERSION ====="
python3 --version

echo "===== GENERATING RESULTS ====="
srun -n 1 python3 scripts/make_results.py

echo "===== GENERATED PLOTS ====="
ls -lh plots/

echo "===== GENERATED TABLES ====="
ls -lh tables/

echo "ALL RESULTS GENERATED SUCCESSFULLY"
