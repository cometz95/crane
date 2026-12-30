# AMARS validation plan for Anvil

Find the fastest AMARS configuration that preserves the climate and chemistry results over 100–200 simulated years. Run the tests on Anvil in the order below. Start with S4, using the SIF from network storage and the case on the compute node’s disk. Measure the launcher’s total memory use to size the science jobs.

## Common setup

- Pin `cometz95/crane` at `b14a4809ec3dc042b85e1752bb41bef4b101f312`. Use the production solver with the condensation energy-balance fix and generate cases with the corrected Great Lakes v2 generator. That generator describes the experiment grid. Adapt the launcher and paths for Anvil.
- Use Photochem `0.9.3` and `photochem_clima_data` `0.3.4`. Verify that S₈ uses `s8_mieparams_...` and H₂SO₄ uses `h2so4_mieparams_...`. For H₂S, the radiation YAML must point to `xS8aer-<band>.pt` and `xH2SO4aer-<band>.pt`. Rebuild compiled opacities from the corrected inputs for science runs.
- Test Case 7 (0.5 bar CO₂, SO₂ source `2e14`), Case 17 (0.5 bar CO₂, H₂S source `2e14`), and Case 25 (1 bar CO₂, SO₂ source `2e12`, historically near collapse). All three have H₂ on. Use the same initial or checkpoint state and forcing for every variant of a case, with separate writable run directories.
- Keep normal temperature-based adaptive stepping and `runtime.bulk_condensation_mass_error_kg_m2: 0.1` enabled in **every** variant, including the 10,000-second reference. Start with `radiation_options.nlyr: 80` and `atmosphere_settings.pchem_nlyr: 80`. Use chemistry every step and zero upper-layer relaxation unless a row says otherwise.
- Use the Anvil `shared` CPU partition with the project's allocation. Wall times here are initial requests. Anvil documents a 96-hour limit on `shared`. [Anvil job limits and accounting](https://docs.rcac.purdue.edu/userguides/anvil/jobs/)

## 1. Validate S4 on Anvil

Use the verified CPU image from Great Lakes build `2580145` and confirm its checksum after transfer. Verify Photochem and PyHARP imports inside it on an Anvil compute node. Confirm the node’s work directory is disk-backed and has space. Bind the staged case directory, resolve its input and output paths, and complete a short coupled smoke test that writes a checkpoint. Restart from that checkpoint and verify that the model advances. [SIF setup and Great Lakes results](anvil_sif_pilot/README.md)

If something fails, inspect the actual log, correct the image, dependency, bind path, or launcher problem, and retry. Report the exact error and what you tried if an access or permissions dependency blocks progress. Keep working through recoverable setup problems. Use the same verified image in S4 and S5. [Anvil Apptainer and filesystem guidance](https://docs.rcac.purdue.edu/userguides/anvil/using_ai_agents/)

Run S4 first on the Case 25 checkpoint using `run_s4_pilot.sbatch`. Run **240,000 simulated seconds** with a **10,000 s climate cap**, chemistry every step, and **2 Photochem threads**. Request two CPUs on `shared` and use the default memory for two cores, approximately **3.70 GiB**. The package build has its own higher memory budget. Record setup, model, sync, total time, and the Slurm step peak.

| Arm | Where software runs | Where AMARS works |
|---|---|---|
| S1 | Conda directly from shared `$PROJECT` | Shared `$SCRATCH` |
| S2 | Same Conda directly from `$PROJECT` | Node-local disk |
| S3 | Same Conda packed in `$PROJECT`, copied and unpacked on the node | Node-local disk |
| S4 | SIF directly from `$PROJECT` | Node-local disk |
| S5 | Byte-identical SIF copied to the node | Node-local disk |

The Great Lakes pilot ran all five arms sequentially on one node and all saved NetCDF variables matched exactly. S4 had the shortest total time and a lower Slurm step peak than S5. It is the Anvil default. Photochem can reread files from the image, and the node can serve those reads from RAM while the data remains cached. Watch for sustained slowdowns after initialization and renewed reads from scratch when cached file data is dropped. If necessary, run S4 and S5 on the same node with the same checkpoint and separate `srun` steps. Compare warmed model throughput, end-to-end time, peak memory, and billed service units. Use S5 if repeated tests show that its node-side image improves production throughput or cost.

Set **M** from a representative job with the chosen thread count. Use the default memory for the allocated cores if it meets **1.5× the observed step peak**. Otherwise, request **1.5× the observed peak rounded up to a whole GiB** and check billing before scaling up. Recheck memory and throughput on the first long segment as checkpoint history grows. Split any trajectory longer than 96 wall hours into segments and copy the paired restart files to scratch when each segment finishes.

## 2. Select the Anvil thread count with short runs

Time **1, 2, 3, and 4 Photochem threads** on both Case 7 and Case 17. Use the winning launcher, a 10,000 s climate cap, chemistry every step, and **240,000 simulated seconds per setting**. Keep the four timings for each case on one node with **1 hour, 4 CPUs, and memory M** per case allocation. Compare model and total wall time, then choose the thread count that gives the best array throughput for the resources it needs. Use that thread count consistently in the remaining matched comparisons.

## 3. Short physics screen

Run the ten rows below on Cases 7, 17, and 25 for **30 runs**. Each covers **2,400,000 simulated seconds (27.8 days)**. Request **1 hour and memory M per run**, with the selected Anvil thread count.

| ID | `max_dyn_timestep_seconds` | `upper_relaxation_layers` | `upper_relaxation_factor` | `photochem_every_steps` | `photochem_forecast_max_seconds` |
|---|---:|---:|---:|---:|---:|
| A | 10000 | 0 | 1 | 1 | null |
| B | null | 0 | 1 | 1 | null |
| R2-2 | null | 2 | 2 | 1 | null |
| R2-5 | null | 2 | 5 | 1 | null |
| R3-2 | null | 3 | 2 | 1 | null |
| R3-5 | null | 3 | 5 | 1 | null |
| F-control | 240000 | 0 | 1 | 1 | null |
| F3 | null | 0 | 1 | 3 | 240000 |
| F6 | null | 0 | 1 | 6 | 240000 |
| F12 | null | 0 | 1 | 12 | 240000 |

All columns belong in the YAML `runtime` block. A and B differ only in the explicit climate cap. Use B to assess relaxation. Compare forecasting with both B and F-control because a forecast time boundary can shorten an otherwise uncapped climate step.

## 4. Find the longest usable forecast window

Use a quiet Case 7 checkpoint and a Case 25 checkpoint near a pressure transition in the **corrected** baseline. Start the independent long A and B controls below as needed to locate that transition. Use B's climate settings and keep relaxation off. Match the starting state within each case.

| Pass | Variants per case | Simulated duration per run | Wall limit / memory |
|---|---|---:|---|
| Duration screen | Every-step control plus **1 day (86400 s), 2.8 days (240000 s), 7 days (604800 s), and 30 days (2592000 s)** | 1 year | 24 hours / M |
| Cadence with no explicit forecast cap | `photochem_every_steps: 12` and `photochem_forecast_max_seconds: null`. Use the same 1-year every-step control | 1 year | 24 hours / M |
| Longer windows, if 30 days passes for that case | Every-step control plus **90 days (7776000 s)** and **1 year (31536000 s)** | 5 years | 48 hours / M |

For the duration-controlled rows, start with `photochem_every_steps: 10000`. Increase it if the cadence prevents the target duration from being reached. Log when each solve starts and how much of its forecast the model actually uses. The first climate step, the step limit, boundary switches, restarts, and the end of the run can shorten a window. Count a weekly, monthly, or yearly trial as evidence for that timescale only if it actually uses several windows of that length. Forecast sample spacing also increases with duration in current Crane. Check that as a separate possible error source if a long-window trial fails.

## 5. Verify the combined settings, then run long

Combine the best passing relaxation and forecasting settings into **C**, allowing either option to stay off. Check C on all three cases before the long run. Use the 27.8-day screen for a short cadence, the 1-year screen for windows evaluated there, or the 5-year screen for the longer windows. Use the corresponding wall and memory request above.

| Case | Long variants | Simulated horizon | Wall limit / memory |
|---|---|---|---|
| 25 | A, B, C | 100 years, extend the matched set to 200 if needed | 72 hours per segment / M |
| 7 | B, C | Same | Same |
| 17 | B, C | Same | Same |

This is **seven long trajectories**. Start with a target of **20 simulated years per segment** and resize using measured Anvil throughput. Keep restart ages aligned within each comparison when possible, and flag differences in restart schedules. `runtime.t_lim` is an absolute model age in seconds. Advance it on each restart. Sync the NetCDF checkpoint and its matching Photochem atmosphere together.

Historically, Case 25 reached half its starting bottom-layer CO₂ pressure at **8.68 years**, fell below 0.10 bar at **29.82 years**, and reached its minimum around **53 years**. These are archived results from before the latest corrections. Extend toward 200 years when collapse is still developing, one variant crosses while another has yet to cross, or more time is needed to compare recovery.

## 6. Reduce vertical resolution last

Once C passes at 80 layers, repeat C on all three cases at **60 climate and 60 Photochem layers**. Try **40/40** if 60/60 passes. Keep the model top and the physical depth of the relaxed region comparable. Screen each resolution for **27.8 days with 1 hour / M**. Run the lowest passing resolution for **100 years** against the existing 80-layer C runs, using **72-hour segments / M**.

## Report and acceptance criteria

- Report effective YAML settings, code and image versions, actual simulated horizon, wall time, peak RAM, Photochem calls, actual forecast intervals, and climate step sizes.
- Compare bottom-layer CO₂ pressure, gross CO₂ fallout, retained surface ice, H₂O precipitation, SO₂ and H₂S abundances and precipitation, and sulfate and S₈ aerosol columns. Compare trajectories at common simulated times as well as cumulative and final values.
- Aim for **5% agreement** on meaningful physical differences and treat **10% as the upper tolerance**. Report absolute as well as relative differences. Use absolute differences for signals near zero.
- For collapse, require the same outcome and check time to a sustained crossing below half the initial bottom-layer CO₂ pressure, minimum pressure, and later recovery separately. Report the interval between saved points that brackets a crossing if a long step limits timing precision.
- Report speedup and physics differences together. A matched final fallout total is one check. Collapse timing and the sulfur and water trajectories are separate checks.
