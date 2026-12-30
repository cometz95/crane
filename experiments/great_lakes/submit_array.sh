#!/bin/bash
#SBATCH --job-name=amars_prod
#SBATCH --account=chengcli0
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=9-00:00:00
#SBATCH --array=32
#SBATCH --output=logs/case_%a.out
#SBATCH --exclude=gl3157

# --- 0. Stagger start ---
sleep $((RANDOM % 120))

# --- 1. Path Definitions ---
REMOTE_ROOT="/nfs/turbo/coe-chengcli/cometz/jan31"
PACKED_ENV="${REMOTE_ROOT}/crane_packed.tar.gz"
PACKED_SCRIPTS="${REMOTE_ROOT}/all_scripts_packed.tar.gz"

# STORAGE STRATEGY:
# Scripts always go to SSD (/tmp). 
# Outputs try HDD (/tmp_data), fallback to SSD (/tmp).

SSD_BASE="/tmp"
if [ -d "/tmp_data" ]; then
    HDD_BASE="/tmp_data"
else
    HDD_BASE="/tmp"
fi

# Define Locations
# NOTE: Configs now explicitly point to /tmp/cometz_scripts
LOCAL_ENV_DIR="${SSD_BASE}/${USER}_conda_env"
LOCAL_SCRIPTS_DIR="${SSD_BASE}/${USER}_scripts" 
MY_LOCAL_DATA_DIR="${HDD_BASE}/${USER}_jobs/case_${SLURM_ARRAY_TASK_ID}"

# Lock files
mkdir -p "${SSD_BASE}/${USER}_locks"
NODE_LOCK="${SSD_BASE}/${USER}_locks/node_setup.lock"
SENTINEL="${LOCAL_ENV_DIR}/.setup_complete"

# --- 1b. Pick the available case directories in sorted order ---
#mapfile -t ALL_CASES < <(find "$REMOTE_ROOT" -maxdepth 1 -mindepth 1 -type d -name 'case*' | sort -V)

#TASK_OFFSET=109   # first SLURM array index you submitted
#INDEX=$((SLURM_ARRAY_TASK_ID - TASK_OFFSET))

#if (( INDEX < 0 || INDEX >= ${#ALL_CASES[@]} )); then
#    echo "ERROR: no case directory for SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
#    echo "Found ${#ALL_CASES[@]} case dirs under $REMOTE_ROOT"
#    exit 1
#fi

#REMOTE_CASE_DIR="${ALL_CASES[$INDEX]}"
#echo "Using remote case dir: $REMOTE_CASE_DIR"

# --- 1b. Find the specific case directory for this task ---
# Find directories that start with "case" followed by the exact task ID
# (e.g., "case109_*")
mapfile -t MATCHING_DIRS < <(find "$REMOTE_ROOT" -maxdepth 1 -mindepth 1 -type d -name "case${SLURM_ARRAY_TASK_ID}_*")

# Fallback: if no underscore was used (e.g., "case109SomethingElse"), try a broader search
if (( ${#MATCHING_DIRS[@]} == 0 )); then
    mapfile -t MATCHING_DIRS < <(find "$REMOTE_ROOT" -maxdepth 1 -mindepth 1 -type d -name "case${SLURM_ARRAY_TASK_ID}*")
fi

# Validation to ensure we found exactly what we need
if (( ${#MATCHING_DIRS[@]} == 0 )); then
    echo "ERROR: Could not find any directory matching case${SLURM_ARRAY_TASK_ID} under $REMOTE_ROOT"
    exit 1
elif (( ${#MATCHING_DIRS[@]} > 1 )); then
    echo "WARNING: Found multiple directories matching case${SLURM_ARRAY_TASK_ID}. Using the first one: ${MATCHING_DIRS[0]}"
fi

REMOTE_CASE_DIR="${MATCHING_DIRS[0]}"
echo "Using remote case dir: $REMOTE_CASE_DIR"

# --- 2. Graceful Shutdown ---
cleanup_on_cancel() {
    echo "Signal received! Syncing..."
    kill $PYTHON_PID $HEARTBEAT_PID $FINAL_SYNC_PID 2>/dev/null
    rsync -avq "$MY_LOCAL_DATA_DIR/" "$REMOTE_CASE_DIR/"
    exit 0
}
trap 'cleanup_on_cancel' SIGTERM SIGINT

# --- 3. Node-Level Setup (Simple & Safe) ---
(
    flock -x 200
    if [ ! -f "$SENTINEL" ]; then
        echo "Job $SLURM_ARRAY_TASK_ID: Setting up SSD environment..."
        
        # Clean slate on SSD
        rm -rf "$LOCAL_ENV_DIR" "$LOCAL_SCRIPTS_DIR"
        
        ENV_STAGING="${LOCAL_ENV_DIR}_staging_$$"
        SCRIPTS_STAGING="${LOCAL_SCRIPTS_DIR}_staging_$$"
        mkdir -p "$ENV_STAGING" "$SCRIPTS_STAGING"

        # Unpack to SSD (/tmp)
        if tar -xzf "$PACKED_ENV" -C "$ENV_STAGING" && \
           tar -xzf "$PACKED_SCRIPTS" -C "$SCRIPTS_STAGING"; then
            
            mv "$ENV_STAGING" "$LOCAL_ENV_DIR"
            # This directory will be /tmp/cometz_scripts
            mv "$SCRIPTS_STAGING" "$LOCAL_SCRIPTS_DIR" 
            
            touch "$SENTINEL"
            echo "Setup complete."
        else
            echo "CRITICAL ERROR: Failed to unpack tarballs."
            rm -rf "$ENV_STAGING" "$SCRIPTS_STAGING"
            exit 1
        fi
    fi
) 200>"$NODE_LOCK"

# Verification
if [ ! -f "$LOCAL_ENV_DIR/bin/activate" ]; then
    echo "CRITICAL ERROR: Conda environment not found."
    exit 1
fi

source "${LOCAL_ENV_DIR}/bin/activate"
export PYTHONPATH="${LOCAL_SCRIPTS_DIR}:${PYTHONPATH}"

# --- 4. Data Staging ---
echo "Staging data to: $MY_LOCAL_DATA_DIR"
rm -rf "$MY_LOCAL_DATA_DIR"
mkdir -p "$MY_LOCAL_DATA_DIR"
rsync -avq "$REMOTE_CASE_DIR/" "$MY_LOCAL_DATA_DIR/"

# --- 5. Config Patching (Fallback for missing HDD) ---
MY_CONFIG=$(ls -1 "${MY_LOCAL_DATA_DIR}/config_"* | head -n1)

# Only if we are forced to use /tmp for OUTPUTS, we patch the config.
# (Scripts are already pointing to /tmp in the config, so they are fine)
if [[ "$HDD_BASE" == "/tmp" ]]; then
    echo "PATCHING: HDD missing. Updating OUTPUT paths to use /tmp..."
    # Replace /tmp_data with /tmp, but only for the job output paths
    sed -i 's|/tmp_data/cometz_jobs|/tmp/cometz_jobs|g' "$MY_CONFIG"
    [ -f "${MY_LOCAL_DATA_DIR}/settings.yaml" ] && sed -i 's|/tmp_data/cometz_jobs|/tmp/cometz_jobs|g' "${MY_LOCAL_DATA_DIR}/settings.yaml"
fi

# --- 6. Background Processes ---
(
    while true; do
        sleep 600
        [ -f "$MY_LOCAL_DATA_DIR/out.nc" ] && rsync -avq "$MY_LOCAL_DATA_DIR/out.nc" "$REMOTE_CASE_DIR/"
        rsync -avq "$MY_LOCAL_DATA_DIR"/atmosphere_intermediate_*.txt "$REMOTE_CASE_DIR/" 2>/dev/null
	[ -f "$MY_LOCAL_DATA_DIR/settings.yaml" ] && rsync -avq "$MY_LOCAL_DATA_DIR/settings.yaml" "$REMOTE_CASE_DIR/"
	[ -d "$MY_LOCAL_DATA_DIR/outputs" ] && rsync -avq --delete "$MY_LOCAL_DATA_DIR/outputs/" "$REMOTE_CASE_DIR/outputs/"
    done
) &
HEARTBEAT_PID=$!

(
    END_TIME_STR=$(scontrol show job $SLURM_JOB_ID | grep -oP 'EndTime=\K\S+')
    END_EPOCH=$(date -d "${END_TIME_STR/T/ }" +%s)
    
    while true; do
        NOW=$(date +%s)
        TIME_LEFT=$((END_EPOCH - NOW))
        if [ $TIME_LEFT -le 10800 ]; then
            sleep $((RANDOM % 900))
            echo "Final 3h warning: Syncing ALL data..."
            rsync -avq "$MY_LOCAL_DATA_DIR/" "$REMOTE_CASE_DIR/"
            break
        fi
        sleep 600
    done
) &
FINAL_SYNC_PID=$!

# --- 7. Execution ---
cd "$MY_LOCAL_DATA_DIR" || exit 1
echo "Launching Python for Case $SLURM_ARRAY_TASK_ID..."

# Scripts are now reliably at /tmp/cometz_scripts via config + unpack
python -u "${LOCAL_SCRIPTS_DIR}/amars.py" "$MY_CONFIG" &
PYTHON_PID=$!

model_status=0
wait "$PYTHON_PID" || model_status=$?

# --- 8. Final Cleanup ---
kill $HEARTBEAT_PID $FINAL_SYNC_PID 2>/dev/null
echo "AMARS exited with status $model_status. Final sync..."
rsync -avq "$MY_LOCAL_DATA_DIR/" "$REMOTE_CASE_DIR/"
rm -rf "$MY_LOCAL_DATA_DIR"
echo "Done."
exit "$model_status"
