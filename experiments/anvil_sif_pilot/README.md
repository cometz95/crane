# AMARS S4 launcher and pilot handoff

Use **S4 on Anvil**. Keep the read-only SIF on network storage, stage the case onto the compute node’s disk, and copy results to `$SCRATCH` before the allocation ends. Keep the reusable image in `$PROJECT`. Here, **node** means the compute node’s own disk and **scratch** means the network filesystem. Use disk-backed `$SLURM_TMPDIR` or `/tmp` on the compute node.

AMARS starts the container once per model run. It creates a Photochem model on each chemistry call, and Photochem can reread packaged data such as cross sections. The node reads image blocks over the network on first use and again if it has dropped them from RAM to make room. Repeated reads can use the node’s page cache. Case reads, NetCDF writes and merges, and intermediate atmosphere updates use the node’s disk. S5 copies the entire SIF to the node first. Use it as a fallback if shared-image reads become a sustained bottleneck.

## Get the launchers from GitHub

Clone the `anvil-s4-launcher` branch of `cometz95/crane` onto Anvil. In the checkout, `experiments/anvil_sif_pilot/build_and_smoke.sbatch` builds and verifies the SIF, and `experiments/anvil_sif_pilot/run_s4_pilot.sbatch` runs S4. The source modules are at the root of the same checkout. [GitHub pilot directory](https://github.com/cometz95/crane/tree/anvil-s4-launcher/experiments/anvil_sif_pilot)

```bash
git clone --branch anvil-s4-launcher https://github.com/cometz95/crane.git "$PROJECT/crane-anvil-s4"
```

For an existing Crane checkout, run `git fetch origin anvil-s4-launcher` followed by `git switch -c anvil-s4-launcher FETCH_HEAD`. Transfer the verified SIF and the Case 25 fixture separately from the Great Lakes pilot workspace using the paths below.

## Verified Great Lakes results

On December 30, 2026, `sbatch --test-only --account=atreya0` accepted the requests on `standard`. Build job `2580145` completed on `gl3011` in `00:09:54`. Staging job `2580790` completed on `gl3036` in `00:03:03`. Both exited `0:0`. The staging job requested two CPUs and 8 GiB. Its five arms ran sequentially on one node with node XFS, two Photochem threads, and the same Case 25 checkpoint. Each reached 20,000 simulated seconds with two saved steps. All 26 saved NetCDF variables matched exactly, including the final bottom CO₂ partial pressure of 50,182.234 Pa.

| Arm | Software and case placement | Setup (s) | Model (s) | Sync (s) | Total (s) | Model peak (KiB) | Slurm step MaxRSS (KiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| S1 | Conda and case on network storage | 0.530 | 38.685 | 0.002 | 39.217 | 518988 | 678000 |
| S2 | Conda on network storage, case on node | 0.067 | 31.043 | 0.019 | 31.130 | 518160 | 373896 |
| S3 | Conda unpacked on node, case on node | 15.427 | 28.843 | 0.019 | 44.289 | 520456 | 2989184 |
| **S4** | **SIF on network storage, case on node** | **0.072** | **30.021** | **0.020** | **30.113** | **517464** | **784060** |
| S5 | SIF copied to node, case on node | 2.090 | 28.301 | 0.021 | 30.411 | 514256 | 1869080 |

S4 and S5 finished within 0.30 s. Their model memory was close to 0.49 GiB. S4’s Slurm step MaxRSS was 0.75 GiB, compared with 1.78 GiB for S5. The step peak covers staging, model execution, and sync. Great Lakes’ Slurm accounting can include file cache. S2’s Slurm value was below its process peak measured by `/usr/bin/time`. These are single short runs. The model timer includes imports and initialization, so the pilot leaves the steady-state speed difference unresolved.

On Great Lakes the raw outputs are `sif-build-2580145.out`, `builds/2580145/`, `sif-benchmark-2580790.out`, and `benchmarks/2580790/` under `amars_grid_analysis/anvil_sif_pilot`. Each arm’s `slurm-step.txt` identifies its accounting record.

S4-only job `2582903` then passed the 1,000-second Case 25 check on `gl3059` with an image directory containing just `crane.sif` and `verified`. It exited `0:0` in 29 s with a `3792M` request, a 26.305 s S4 total, and step MaxRSS of 786456 KiB. The Great Lakes invocation needed the command-line overrides `--partition=standard --account=atreya0 --mem=3792M`. The Anvil launcher uses `shared` and takes the site memory default.

## Reproduce the working SIF

The tested source is Crane commit `b14a4809ec3dc042b85e1752bb41bef4b101f312`. All six files matched the Great Lakes pilot’s `source/` directory. The portable `fixture/` is the staged Case 25 checkpoint with the corrected S₈ and H₂SO₄ opacities.

To set up a pilot workspace from this Crane checkout, copy these launchers and the six model files. Transfer the portable Case 25 directory from the Great Lakes workspace to `$pilot/fixture` with `run.yaml` at its root. The existing Great Lakes workspace already has this layout.

```bash
crane_checkout=/path/to/crane
pilot=/path/to/amars-sif-pilot
mkdir -p "$pilot/source"
cp "$crane_checkout"/experiments/anvil_sif_pilot/{*.sbatch,staging_arm.sh,prepare_run.py,check_run.py} "$pilot/"
cp "$crane_checkout"/{amars.py,amars_rt.py,crane_functions.py,crane_yaml_loader.py,photochem_utils.py,rfmlib.py} "$pilot/source/"
```

For Anvil, first transfer `crane.sif`, `crane.sif.sha256`, and `verified` from Great Lakes `builds/2580145` to a directory under `$PROJECT`. The S4 launcher needs only the image and verification marker. The recorded SHA-256 is `ab64a2f8cfa22924e2e6560c29a621ea250c0319e08b9de89d26e1750169813c`. The checksum file written by the build contains the original path. Run the following from the image directory to verify the transferred copy.

```bash
awk 'NR == 1 {printf "%s  crane.sif\n", $1}' crane.sif.sha256 | sha256sum --check -
```

On an Anvil compute node, verify the image’s runtime before starting the timed run. Make Apptainer available in the job environment and run this from the image directory.

```bash
apptainer exec --cleanenv crane.sif /usr/bin/env LD_LIBRARY_PATH=/opt/crane/lib \
  /opt/crane/bin/python -B -c 'import torch, pyharp, photochem, netCDF4; assert torch.version.cuda is None'
```

If rebuilding, make Apptainer or Singularity and Conda available in the submission environment. A fresh build makes a CPU-only Python 3.13 environment with Photochem `0.9.3`, `photochem_clima_data` `0.3.4`, CPU Torch `2.7.1+cpu`, and PyHARP `1.7.6`. The successful Great Lakes job reused the environment from job `2577385`.

```bash
cd "$pilot"
sbatch --test-only --account=atreya0 build_and_smoke.sbatch builds/2577385/conda
sbatch --wait --parsable --account=atreya0 build_and_smoke.sbatch builds/2577385/conda
# Drop the final argument to build a fresh Conda environment.
```

The build makes a Rocky Linux 8 sandbox with `build --fix-perms --sandbox`. It uses `conda-pack --dest-prefix /opt/crane` and extracts that tar into the sandbox. Before building the SIF, it makes the packaged `/opt/crane` tree readable and traversable with `chmod -R a+rX`. That last step fixed the `PermissionError` opening `/opt/crane/lib/python3.13/site-packages/torch/__init__.py` in image build `2579170`. Apply it to the packaged tree in the sandbox.

The smoke job uses `exec --cleanenv` with the source bound read-only and the staged case bound read-write. It sets the working directory to the case, passes `LD_LIBRARY_PATH=/opt/crane/lib` and a node-side `MPLCONFIGDIR`, and invokes `/opt/crane/bin/python`. It checks imports inside the SIF, runs to 500 simulated seconds, then restarts from that checkpoint and advances to 1,000 seconds while reusing the CIA tables. The build writes the image, checksum, `verified`, and Conda and pip manifests. The separate `crane-conda.tar.gz` is for S3. Great Lakes recorded almost 8 GiB for the build step with an 8 GiB request. Budget `--mem=10G` for a one-time Anvil rebuild if needed.

## Anvil memory request and next run

For the first S4 pilot use Anvil `shared`, one task, two CPUs, and `runtime.photochem_threads: 2`. **Leave `--mem` and `--mem-per-cpu` unset** to use the two-core default. Purdue documents about 1,896 MB per core, or approximately 3.70 GiB for two cores. A `--mem=4G` request can go above the two-core billing tier. The S4-only launcher leaves memory unset and accepts an image directory with no Conda archive. [Anvil job accounting](https://docs.rcac.purdue.edu/userguides/anvil/jobs/#job-accounting)

```bash
cd "$pilot"
sbatch --test-only --account="$ANVIL_ACCOUNT" run_s4_pilot.sbatch "$PROJECT/crane-runtime" 240000
sbatch --wait --parsable --account="$ANVIL_ACCOUNT" run_s4_pilot.sbatch "$PROJECT/crane-runtime" 240000
```

`run_s4_pilot.sbatch` is a Case 25 validation launcher. It copies the case onto the node, runs the SIF from its network location, and returns `out.nc`, the atmosphere file, the log, and timing data to `benchmarks/JOB_ID/` in the submit directory. It checks the checkpoint age. For production, use the same container invocation with a case-specific YAML and return the NetCDF and matching Photochem atmosphere together to scratch. The Great Lakes v2 generator can emit absolute paths in the case and radiation YAML. Remap those paths and stage their referenced inputs so the model actually works from the node’s disk.

Measure a representative S4 segment at the chosen production thread count before launching the full array. Keep the default memory if it is at least 1.5× the measured representative peak. If more is needed, request 1.5× the observed peak rounded up to a whole GiB and verify Anvil’s billing allocation. Check the first long segment as its NetCDF history grows. Anvil limits `shared` allocations to 96 wall hours. Split a ten-wall-day trajectory into restartable segments and return the paired restart files to scratch after each one. [Anvil partition limits](https://docs.rcac.purdue.edu/userguides/anvil/jobs/)

Keep S4 unless the representative segment shows sustained slowdowns after initialization consistent with repeated network reads from the image. A drop in cached file data under memory pressure can cause rereads from scratch. Slurm `MaxRSS` alone cannot identify those reads. Watch model progress and filesystem reads after warm-up. If available, the job’s cgroup `memory.stat` counters `file` and `workingset_refault_file` can help identify file-cache reclaim and refaults across the workload. They do not identify individual SIF reads. If the slowdown is unclear, repeat the same case and thread count with S5 and compare time per simulated day, peak memory, and billed service units. The full benchmark accepts selected arms after the duration, for example `benchmark_staging.sbatch BUILD_DIR 240000 S4 S5`. [Anvil validation plan](../ANVIL_VALIDATION_PLAN.md)
