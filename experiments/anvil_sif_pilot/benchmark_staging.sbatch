#!/usr/bin/env bash
#SBATCH --job-name=crane-sif-io
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=sif-benchmark-%j.out

set -euo pipefail

workspace=${SLURM_SUBMIT_DIR:?Submit from the anvil_sif_pilot directory}
build=$(realpath "${1:?Pass the successful build directory}")
horizon=${2:-20000}
[[ "$horizon" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer test duration" >&2; exit 2; }
arms=("${@:3}")
if (( ${#arms[@]} == 0 )); then
    arms=(S1 S2 S3 S4 S5)
fi

test -f "$build/verified"
for arm in "${arms[@]}"; do
    case "$arm" in
        S1|S2) test -x "$build/conda/bin/python" ;;
        S3) test -f "$build/crane-conda.tar.gz" ;;
        S4|S5) test -f "$build/crane.sif" ;;
        *) echo "Unknown staging arm $arm" >&2; exit 2 ;;
    esac
done

results="$workspace/benchmarks/$SLURM_JOB_ID"
mkdir -p "$results"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/crane-sif-io.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
findmnt -T "$scratch" -o TARGET,FSTYPE,SOURCE

printf 'arm\tstaging_seconds\tmodel_seconds\tsync_seconds\ttotal_seconds\tmodel_peak_KiB\n' > "$results/summary.tsv"
for arm in "${arms[@]}"; do
    srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" bash "$workspace/staging_arm.sh" \
        "$arm" "$workspace" "$build" "$scratch" "$results" "$horizon"
    cat "$results/$arm/timing.tsv" >> "$results/summary.tsv"
done
cat "$results/summary.tsv"
