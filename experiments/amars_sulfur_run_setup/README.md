# AMARS sulfur run setup

- **v1** runs Crane’s original generator with the grid and templates used by the root `master_yaml_creater.py`. Run `master_yaml_creater_v1.py` from a legacy input directory containing `crane_config.yaml` and `batch_template.sh`. The original root entry point is also available.
- **v2** reproduces the 60-case Great Lakes Jan31 experiment and writes fresh-start AMARS configurations. It uses the experiment template in this directory and works with the Crane Photochem 0.9.3 port.
- `run_case.sh` launches one case natively on Cloudy. `submit_array.sh` contains the historical Great Lakes Slurm launcher. The old `experiments/great_lakes` path resolves to this directory.

## Generate the v2 grid

From the Crane checkout on Cloudy, use the pinned CPU environment and point the generator at the input assets in the checkout. See the [Cloudy validation plan](CLOUDY_VALIDATION_PLAN.md) for the tests and the 20-core layout.

```bash
setup=experiments/amars_sulfur_run_setup
.env/bin/python "$setup/master_yaml_creater_v2.py" \
  --input-dir "$PWD" --output-dir "$HOME/amars-sulfur-grid"
"$setup/run_case.sh" /path/to/prepared/variant/config.yaml
```

The input directory supplies `settings.yaml`, `amars-ck_SO2.yaml`, `amars-ck_H2S.yaml`, their correlated-k tables, the CIA and Mie opacity inputs, `Sun_3.5Ga.txt`, and `zahnle_amars.yaml`. The generator uses the six bundled profiles when the input directory has no historical profile files. Pass `--profiles-dir` to select one complete alternative set. `run_case.sh` runs from the config’s directory using `.env/bin/python`. Set `AMARS_PYTHON` to an absolute interpreter path or a command on `PATH` to use another environment.

Each case directory contains the AMARS configuration and copies of the chemistry and radiation settings. Shared data files remain in the input directory. For a launcher that stages files to compute-node storage, pass `--node-jobs-root` for the parent of `case_1`, `case_2`, and so on, and `--node-input-dir` for the staged shared assets. The generated paths are already resolved for the chosen layout.

## Starting profiles and rebalancing

`starting_profiles/` contains the exact Great Lakes Jan31 Photochem atmosphere files expected by v2. They were copied from the historical low-SO₂ cases at a source flux of `2` molecules/cm²/s. Each contains 80 layers. The files are archived starts from before the current radiation corrections. Use the same archived start for every variant of a case in the matched speed and physics tests.

| Historical case | Configured CO₂ pressure | H₂ |
|---|---:|---|
| 109 | 0.5 bar | On |
| 110 | 0.5 bar | Off |
| 111 | 1.0 bar | On |
| 112 | 1.0 bar | Off |
| 113 | 1.5 bar | On |
| 114 | 1.5 bar | Off |

Cases 113 and 114 keep the historical `CO2_2e6` folder label. The v2 generator uses a 1.5 bar CO₂ boundary for those cases.

To rebalance on Cloudy, generate a separate grid with `--flux 2` and run its six **SO₂** cases using the corrected radiation and Mie inputs. The generated grid also contains H₂S cases. Use the conservative 10,000 s climate cap, chemistry every step, and the same 80-layer baseline settings as the validation plan. Check the late-run trends in temperature, pressure, and condensate before choosing a new start. Keep each new atmosphere paired with its coupled checkpoint and surface temperature. Export rebalanced profiles to a separate directory using the same relative filenames and pass that directory with `--profiles-dir` if adopting them for future fresh starts. Update the associated `radiation_options.btemp0` in the generated configs to the rebalanced surface temperature. Compare all matched variants from the same choice of start.

## v2 experiment settings

- The grid combines 0.5, 1.0, and 1.5 bar CO₂, SO₂ and H₂S sources, five fluxes from `2e8` to `2e16` molecules/cm²/s in two-decade increments, and H₂ on and off. The default aerosol radius is 0.1 µm.
- Starting surface temperatures and Photochem profiles are selected together by CO₂ pressure and H₂ state. In increasing CO₂ pressure order, the three H₂-on temperatures are 261.37, 261.457, and 261.531 K. The H₂-off temperatures are 219.834, 223.121, and 225.763 K.
- The H₂-off lower-boundary pressure is 0.1 Pa by default, written as 1 dyn/cm² in the case YAML. This is a historical experiment setting. `--h2-off-pa` allows a controlled comparison at another pressure.
- The historical eruption shutoff is at 315,400,000 s for `2e16` molecules/cm²/s and 3,154,000,000 s for `2e15`, approximately 10 and 100 model years. At the switch, the Crane loader prepares a second chemistry settings file with a residual source of 10 molecules/cm²/s. The 100-year setting applies when `2e15` is included explicitly.
- Repeat `--radius-um` to select multiple radii. Each selects both the sulfate and elemental sulfur Mie opacity tables for that radius. Repeat `--flux` to replace the default flux list.

The built-in defaults reproduce the scientific settings of Jan31 cases 1 through 60. Case folders are generated with fresh-start flags and paths for the chosen run layout.
