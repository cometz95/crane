#!/usr/bin/env bash
#SBATCH --job-name=crane-s4-pilot
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=sif-s4-%j.out

set -euo pipefail

workspace=${SLURM_SUBMIT_DIR:?Submit this script from the pilot workspace}
build=${1:?Pass the verified SIF directory}
horizon=${2:-240000}

# Run the S4 benchmark using the two-core memory default on Anvil.
exec bash "$workspace/benchmark_staging.sbatch" "$build" "$horizon" S4
