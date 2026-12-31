# AMARS speed and physics tests on Cloudy

Use Cloudy’s 20 dedicated CPU cores to choose the fastest AMARS settings that preserve the climate and chemistry trajectories. All run durations below are **simulated time**. Let long runs advance on Cloudy and keep restart checkpoints at useful intervals.

## Common setup

- Use the Crane solver baseline from `b14a4809ec3dc042b85e1752bb41bef4b101f312`, with Photochem `0.9.3` and `photochem_clima_data` `0.3.4`. Generate cases with the v2 generator and the six archived starts in [this run setup](README.md). Use a single set of starts for each matched comparison.
- Verify S₈ uses `s8_mieparams_...` and H₂SO₄ uses `h2so4_mieparams_...`. For H₂S runs, the radiation YAML must use `xS8aer-<band>.pt` and `xH2SO4aer-<band>.pt`. Rebuild compiled opacities from the corrected inputs.
- Use **Case 7** (0.5 bar CO₂, SO₂ source `2e14`), **Case 17** (0.5 bar CO₂, H₂S source `2e14`), and **Case 25** (1 bar CO₂, SO₂ source `2e12`, historically near collapse). All three have H₂ on. Within a comparison, start every variant of a case from the same coupled state and forcing. Give each a separate writable run directory.
- Start with `radiation_options.nlyr: 80` and `atmosphere_settings.pchem_nlyr: 80`. Keep the adaptive temperature rule and `runtime.bulk_condensation_mass_error_kg_m2: 0.1` active throughout, including the 10,000-second control. Use chemistry every step and zero upper-layer relaxation unless specified below.

## 1. Choose the Photochem thread count

Run **1, 2, 3, and 4 Photochem threads** on **both Cases 7 and 17**, for eight runs of **240,000 seconds** each. Set `runtime.photochem_threads` to the tested count, cap the climate step at **10,000 s**, and solve chemistry every step. Compare like-for-like runs on Cloudy with the same background load. Keep any other numerical library thread pools at one where possible.

| Photochem threads per run | Maximum simultaneous runs on 20 cores |
|---:|---:|
| 1 | 20 |
| 2 | 10 |
| 3 | 6 |
| 4 | 5 |

Record wall time per case and use it to estimate **total simulated time advanced per wall hour** at each concurrency. Check that performance holds with multiple jobs running if the leading choices are close. Choose the thread count for ensemble throughput and use it consistently in the physics comparisons.

## 2. Run the short physics screen

Run these **10 settings on all three cases** for **30 runs of 2,400,000 seconds (27.8 days)**. All columns are in the YAML `runtime` block.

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

Compare **A versus B** for the climate step cap. Compare **R2/R3 versus B** for upper-layer relaxation. Compare **F3/F6/F12 versus B and F-control** for chemistry forecasting. The forecast boundary can itself cap a climate step, which is why the 240,000-second every-step control is included.

## 3. Find the longest usable chemistry forecast

Use a quiet **Case 7** checkpoint and a **Case 25** checkpoint near a pressure transition in the corrected baseline. Start the long Case 25 A and B controls as soon as the thread count is chosen so they can locate that transition. Match the checkpoint within each case, use B’s climate settings, and leave relaxation off.

| Pass | Variants for each case | Duration per run |
|---|---|---:|
| Forecast duration | Every-step control and forecast caps of **1 day (86400 s)**, **2.8 days (240000 s)**, **7 days (604800 s)**, and **30 days (2592000 s)** | 1 year |
| Uncapped cadence | `photochem_every_steps: 12` and `photochem_forecast_max_seconds: null`. Reuse the matched 1-year control. | 1 year |
| Longer forecasts, if 30 days passes for that case | A matched every-step control and caps of **90 days (7776000 s)** and **1 year (31536000 s)** | 5 years |

For the duration-controlled rows, start with `photochem_every_steps: 10000`. Increase it if the climate-step count cuts windows short. Record the actual duration used from every forecast. The initial step, boundary switches, restarts, and the end of the run can cut a window short. Assess each target duration only after several windows of that length were actually used. If a long-window trial fails, check forecast sample spacing as a possible source of error.

## 4. Validate the combined settings and the long trajectories

Combine the best passing relaxation and forecasting settings into **C**. Either feature can stay off if it failed the checks. Test C on **all three cases** before committing to the long run. Use a **27.8-day** screen for short cadence settings, **1 year** for windows evaluated in the 1-year tests, or **5 years** for windows evaluated in the 5-year tests.

| Case | Long variants | Target |
|---|---|---|
| 25 | A, B, C | 100 years, extend the matched set to 200 if needed |
| 7 | B, C | 100 years, extend the matched set to 200 if needed |
| 17 | B, C | 100 years, extend the matched set to 200 if needed |

These are **seven long trajectories**. Keep the NetCDF checkpoint and matching Photochem atmosphere together. If using restart segments, start with roughly **20 simulated years** per segment, align restart ages across variants where possible, and advance `runtime.t_lim` as an **absolute model age** in seconds.

For Case 25, the archived run crossed half its initial bottom-layer CO₂ pressure at **8.68 years** and 0.10 bar at **29.82 years**, with a minimum around **53 years**. Use the corrected A and B controls to locate those events for the current code. Extend toward 200 years if collapse or recovery is still evolving or the matched variants have yet to settle on the same outcome.

## 5. Reduce vertical resolution last

Once C passes at **80 climate and 80 Photochem layers**, screen C on all three cases at **60/60** for **27.8 days**. Try **40/40** at the same horizon if 60/60 passes. Keep the model top and the physical depth of the relaxed region comparable. Run the lowest passing resolution on all three cases for **100 years** against their existing 80-layer C trajectories.

## Compare and report

- Record the source and dependency versions, effective YAML, simulated horizon, wall time, Photochem calls, actual forecast intervals, and climate step sizes. Report speedup and physics changes together.
- Compare trajectories at common simulated ages, along with cumulative totals and endpoints. Track bottom-layer CO₂ pressure, gross CO₂ fallout, retained surface CO₂ ice, H₂O precipitation, SO₂ and H₂S abundances and precipitation, and sulfate and S₈ aerosol columns.
- Aim for **5% agreement** where the signal is meaningful and use **10% as the upper tolerance**. Include absolute differences, especially near zero.
- Require the same collapse outcome. Compare the time of sustained crossing below half the initial bottom-layer CO₂ pressure, minimum pressure, and later recovery. Report the interval between saved points if it limits crossing-time precision.
