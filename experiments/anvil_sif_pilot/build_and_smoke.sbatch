#!/usr/bin/env bash
#SBATCH --job-name=crane-sif-smoke
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:35:00
#SBATCH --output=sif-build-%j.out

set -euo pipefail

workspace=${SLURM_SUBMIT_DIR:?Submit this script from the anvil_sif_pilot directory}
test -f "$workspace/source/amars.py"
test -f "$workspace/fixture/run.yaml"
if command -v apptainer >/dev/null; then
    container=$(command -v apptainer)
else
    container=$(command -v singularity)
fi
conda_exe=${CONDA_EXE:-$(command -v conda)}
result="$workspace/builds/$SLURM_JOB_ID"
mkdir -p "$workspace/builds"
mkdir "$result"
scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/crane-sif-build.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

export CONDA_PKGS_DIRS="$scratch/conda-pkgs"
export SINGULARITY_TMPDIR="$scratch" APPTAINER_TMPDIR="$scratch"
export SINGULARITY_CACHEDIR="$scratch/singularity-cache" APPTAINER_CACHEDIR="$scratch/apptainer-cache"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1

echo "Using $container and $conda_exe on $(hostname)"
if [[ $# -gt 0 ]]; then
    runtime=$(realpath -e "$1")
    test -x "$runtime/bin/python"
    test -x "$runtime/bin/conda-pack"
    ln -s -- "$runtime" "$result/conda"
    echo "Reusing installed CPU environment at $runtime"
else
    echo "Building CPU environment in $result/conda"
    runtime="$result/conda"
    "$conda_exe" create --yes --prefix "$runtime" --no-pin --override-channels -c conda-forge \
        'python=3.13' 'photochem=0.9.3' 'photochem_clima_data=0.3.4' \
        'numpy=2.2.6' 'scipy=1.16.1' 'matplotlib-base=3.10.6' 'threadpoolctl=3.6.0' \
        pip conda-pack
    "$runtime/bin/python" -m pip install --timeout 25 --retries 2 \
        --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.1+cpu'
    "$runtime/bin/python" -m pip install --timeout 25 --retries 2 \
        'pyharp==1.7.6' 'pydisort==1.3.3' 'netCDF4==1.7.2' 'pandas==2.3.2' \
        'xarray==2025.11.0' 'ruamel.yaml==0.18.15'
fi
env LD_LIBRARY_PATH="$runtime/lib" "$runtime/bin/python" -c 'from importlib.metadata import version; import torch, pyharp, photochem, netCDF4; assert version("photochem") == "0.9.3"; assert version("photochem_clima_data") == "0.3.4"; assert torch.version.cuda is None; print("Verified CPU runtime", torch.__version__, version("pyharp"), version("photochem"), flush=True)'
"$conda_exe" list --prefix "$runtime" --explicit > "$result/conda-explicit.txt"
"$runtime/bin/python" -m pip freeze > "$result/pip-freeze.txt"

echo 'Building the read-only SIF'
rootfs="$scratch/rootfs"
base=${CRANE_BASE_IMAGE:-docker://rockylinux:8}
"$container" build --fix-perms --sandbox "$rootfs" "$base"
mkdir -p "$rootfs/opt/crane"
"$runtime/bin/conda-pack" -p "$runtime" --dest-prefix /opt/crane \
    --format tar --n-threads 1 -o "$scratch/prefixed.tar"
tar -xf "$scratch/prefixed.tar" -C "$rootfs/opt/crane"
rm -- "$scratch/prefixed.tar"
# The image mounts the environment with container ownership. Runtime users
# need read and directory traversal access to this packaged copy.
chmod -R a+rX "$rootfs/opt/crane"
"$container" build "$scratch/crane.sif" "$rootfs"
"$container" sif list "$scratch/crane.sif"
cp -- "$scratch/crane.sif" "$result/crane.sif"
sha256sum "$result/crane.sif" > "$result/crane.sif.sha256"

case_dir="$scratch/case25"
cp -a "$workspace/fixture" "$case_dir"
mkdir -p "$case_dir/.mpl"
container_python=("$container" exec --cleanenv --bind "$workspace:$workspace:ro,$case_dir:$case_dir"
    --pwd "$case_dir" "$scratch/crane.sif" /usr/bin/env
    LD_LIBRARY_PATH=/opt/crane/lib MPLCONFIGDIR="$case_dir/.mpl" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    /opt/crane/bin/python -B -W ignore::DeprecationWarning)

"${container_python[@]}" -c 'from importlib.metadata import version; import torch, pyharp, photochem, netCDF4; assert version("photochem") == "0.9.3"; assert version("photochem_clima_data") == "0.3.4"; assert torch.version.cuda is None; print("Verified CPU runtime", torch.__version__, version("pyharp"), version("photochem"), flush=True)'

for end in 500 1000; do
    reuse=()
    if [[ "$end" == 1000 ]]; then
        reuse=(--reuse-cia)
    fi
    "${container_python[@]}" "$workspace/prepare_run.py" run.yaml "smoke-$end.yaml" \
        --end-seconds "$end" --threads 1 "${reuse[@]}"
    if ! /usr/bin/time -v -o "$result/time-$end.txt" "${container_python[@]}" -u \
        "$workspace/source/amars.py" "smoke-$end.yaml" > "$result/run-$end.log" 2>&1; then
        tail -n 30 "$result/run-$end.log" >&2
        exit 1
    fi
    "${container_python[@]}" "$workspace/check_run.py" out.nc "$end"
done

"$runtime/bin/conda-pack" -p "$runtime" --format tar.gz --n-threads 1 \
    -o "$scratch/crane-conda.tar.gz"
mv -- "$scratch/crane-conda.tar.gz" "$result/crane-conda.tar.gz"
date -Is > "$result/verified"
echo "Verified coupled 500 s run and restart to 1000 s in $result/crane.sif"
