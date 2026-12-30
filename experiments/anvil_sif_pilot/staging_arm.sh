#!/usr/bin/env bash
set -euo pipefail

arm=$1
workspace=$2
build=$3
scratch=$4
results=$5
horizon=$6
result="$results/$arm"
mkdir "$result"
printf '%s.%s\n' "${SLURM_JOB_ID:?}" "${SLURM_STEP_ID:?}" > "$result/slurm-step.txt"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
start=$(date +%s%N)
if [[ "$arm" == S1 && -n ${CRANE_SHARED_WORK:-} ]]; then
    case_dir="$CRANE_SHARED_WORK/crane-$SLURM_JOB_ID-$arm"
elif [[ "$arm" == S1 ]]; then
    case_dir="$result/case25"
else
    case_dir="$scratch/$arm/case25"
fi
mkdir -p "$case_dir"
cp -a "$workspace/fixture/." "$case_dir/"
mkdir -p "$case_dir/.mpl"
export MPLCONFIGDIR="$case_dir/.mpl"
sed -i "s/^  t_lim: .*/  t_lim: $horizon/" "$case_dir/run.yaml"

runtime=(env "LD_LIBRARY_PATH=$build/conda/lib" "$build/conda/bin/python" -B -W ignore::DeprecationWarning)
case "$arm" in
    S1|S2) ;;
    S3)
        environment="$scratch/$arm/conda"
        mkdir "$environment"
        tar -xzf "$build/crane-conda.tar.gz" -C "$environment"
        env LD_LIBRARY_PATH="$environment/lib" "$environment/bin/python" "$environment/bin/conda-unpack"
        runtime=(env "LD_LIBRARY_PATH=$environment/lib" "$environment/bin/python" -B -W ignore::DeprecationWarning)
        ;;
    S4|S5)
        if command -v apptainer >/dev/null; then
            container=$(command -v apptainer)
        else
            container=$(command -v singularity)
        fi
        image="$build/crane.sif"
        if [[ "$arm" == S5 ]]; then
            cp -- "$image" "$scratch/$arm/crane.sif"
            image="$scratch/$arm/crane.sif"
        fi
        runtime=("$container" exec --cleanenv --bind "$workspace:$workspace:ro,$case_dir:$case_dir"
            --pwd "$case_dir" "$image" /usr/bin/env
            LD_LIBRARY_PATH=/opt/crane/lib MPLCONFIGDIR="$MPLCONFIGDIR" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
            /opt/crane/bin/python -B -W ignore::DeprecationWarning)
        ;;
    *) echo "Unknown staging arm $arm" >&2; exit 2 ;;
esac

staged=$(date +%s%N)
cd "$case_dir"
status=0
/usr/bin/time -f '%M' -o "$result/model-peak-kib.txt" "${runtime[@]}" -u \
    "$workspace/source/amars.py" run.yaml > run.log 2>&1 || status=$?
finished=$(date +%s%N)
if [[ "$case_dir" != "$result/case25" ]]; then
    cp -- out.nc run.log atmosphere_intermediate_*.txt "$result/"
fi
synced=$(date +%s%N)
if (( status != 0 )); then
    tail -n 25 run.log >&2
    exit "$status"
fi
"${runtime[@]}" "$workspace/check_run.py" out.nc "$horizon" > "$result/endpoint.json"
read -r peak < "$result/model-peak-kib.txt"
awk -v arm="$arm" -v a="$start" -v b="$staged" -v c="$finished" -v d="$synced" -v peak="$peak" \
    'BEGIN {printf "%s\t%.3f\t%.3f\t%.3f\t%.3f\t%s\n", arm, (b-a)/1e9, (c-b)/1e9, (d-c)/1e9, (d-a)/1e9, peak}' \
    > "$result/timing.tsv"
