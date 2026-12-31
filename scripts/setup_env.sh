#!/usr/bin/env bash
set -euo pipefail

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
prefix=${AMARS_ENV_PREFIX:-}
install_hook=false
if_needed=false
while (($#)); do
    case "$1" in
        --prefix)
            [[ $# -ge 2 ]] || { echo "--prefix needs a directory" >&2; exit 2; }
            prefix=$2
            shift 2
            ;;
        --install-hook) install_hook=true; shift ;;
        --if-needed) if_needed=true; shift ;;
        -h|--help)
            echo "Usage: $0 [--prefix DIRECTORY] [--install-hook] [--if-needed]"
            echo "Default: a dedicated .env directory in this checkout."
            echo "--install-hook enables automatic dependency updates after pulls/rebases."
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "$prefix" ]]; then
    prefix=$(git -C "$repo_dir" config --local --get amars.envPrefix || true)
    prefix=${prefix:-"$repo_dir/.env"}
fi
[[ "$prefix" = /* ]] || prefix="$PWD/$prefix"
prefix=$(readlink -m -- "$prefix")
case "$prefix" in /|/usr|/opt|/home|"$repo_dir")
    echo "Choose a dedicated environment directory, not $prefix" >&2; exit 2 ;;
esac
if [[ $(uname -s) != Linux || $(uname -m) != x86_64 ]]; then
    echo "This pinned CPU setup supports Linux x86_64 (Cloudy and Great Lakes)." >&2
    exit 2
fi

# A pull hook and a manual setup must not update the environment concurrently.
mkdir -p -- "$(dirname -- "$prefix")"
exec 9>"${prefix}.setup.lock"
flock 9
fingerprint=$(cat "$repo_dir/environment.yml" "$repo_dir/requirements.txt" \
    "$repo_dir/scripts/setup_env.sh" "$repo_dir/scripts/check_env.py" | sha256sum | cut -d' ' -f1)
stamp="$prefix/.amars-environment.sha256"
up_to_date=false
if $if_needed && [[ -x "$prefix/bin/python" && -f "$stamp" ]] \
    && [[ $(cat "$stamp") == "$fingerprint" ]]; then
    up_to_date=true
    echo "AMARS environment is up to date: $prefix"
fi
if ! $up_to_date; then
    manager=${AMARS_CONDA_EXE:-${CONDA_EXE:-}}
    if [[ -z "$manager" ]]; then
        manager=$(git -C "$repo_dir" config --local --get amars.condaExe || true)
    fi
    if [[ -z "$manager" ]]; then
        for candidate in micromamba mamba conda; do
            if command -v "$candidate" >/dev/null 2>&1; then
                manager=$(command -v "$candidate")
                break
            fi
        done
    fi
    if [[ -z "$manager" ]]; then
        echo "Install Conda/Mamba first, or set AMARS_CONDA_EXE to its executable." >&2
        echo "Then rerun: ./scripts/setup_env.sh --install-hook" >&2
        exit 1
    fi
    if [[ -n ${CONDA_PREFIX:-} && "$prefix" == "$CONDA_PREFIX" ]]; then
        echo "Deactivate this environment before updating it: $prefix" >&2
        exit 1
    fi
    if [[ -e "$prefix" && ! -d "$prefix/conda-meta" ]]; then
        echo "Refusing to overwrite a non-Conda directory: $prefix" >&2
        exit 1
    fi
    rm -f -- "$stamp"
    if [[ -d "$prefix/conda-meta" ]]; then
        CONDA_ALWAYS_YES=true MAMBA_ALWAYS_YES=true \
            "$manager" env update --prefix "$prefix" --file "$repo_dir/environment.yml"
    else
        "$manager" env create --prefix "$prefix" --file "$repo_dir/environment.yml" --yes
    fi
    "$prefix/bin/python" -m pip install --requirement "$repo_dir/requirements.txt"
    PYTHONDONTWRITEBYTECODE=1 "$prefix/bin/python" "$repo_dir/scripts/check_env.py"
    # A failed install/import must never leave a success marker.
    printf '%s\n' "$fingerprint" > "$stamp.tmp"
    mv -- "$stamp.tmp" "$stamp"
fi

if $install_hook; then
    hooks=$(git -C "$repo_dir" config --local --get core.hooksPath || true)
    if [[ -n "$hooks" && "$hooks" != .githooks ]]; then
        echo "Existing core.hooksPath=$hooks was preserved." >&2
        echo "Chain your hook to .githooks/post-merge to enable AMARS updates." >&2
        exit 1
    fi
    for hook in post-merge post-rewrite; do
        old_hook=$(git -C "$repo_dir" rev-parse --git-path "hooks/$hook")
        [[ "$old_hook" = /* ]] || old_hook="$repo_dir/$old_hook"
        if [[ -z "$hooks" && -x "$old_hook" ]]; then
            echo "Existing $hook hook was preserved; chain it to .githooks/$hook." >&2
            exit 1
        fi
    done
    git -C "$repo_dir" config --local amars.envPrefix "$prefix"
    if [[ -n ${manager:-${AMARS_CONDA_EXE:-${CONDA_EXE:-}}} ]]; then
        git -C "$repo_dir" config --local amars.condaExe "${manager:-${AMARS_CONDA_EXE:-${CONDA_EXE:-}}}"
    fi
    git -C "$repo_dir" config --local core.hooksPath .githooks
    echo "Automatic environment updates enabled after pulls and rebases."
fi
echo "Run AMARS with: $prefix/bin/python $repo_dir/amars.py /path/to/config.yaml"
echo "Or activate with: conda activate $prefix"
