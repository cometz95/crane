# AMARS case generators

- **v1** runs Crane’s original generator with the grid and templates used by the root `master_yaml_creater.py`. Run `master_yaml_creater_v1.py` from a legacy input directory containing `crane_config.yaml` and `batch_template.sh`. The original root entry point is also available.
- **v2** reproduces the 60-case Great Lakes Jan31 experiment and writes fresh-start AMARS configurations. It uses the experiment template in this directory and works with the Crane Photochem 0.9.3 port.

## Generate the v2 grid

From a Crane checkout with PyYAML installed, point the generator at the Jan31 asset directory and a separate output directory.

```bash
python experiments/great_lakes/master_yaml_creater_v2.py \
  --input-dir /path/to/jan31 \
  --output-dir /path/to/new-grid
```

The input directory supplies `settings.yaml`, `amars-ck_SO2.yaml`, `amars-ck_H2S.yaml`, their correlated-k tables, the CIA and Mie opacity inputs, `Sun_3.5Ga.txt`, and `zahnle_amars.yaml`. It also supplies the six starting-profile directories `case109_*` through `case114_*`. Use `--profiles-dir` if those directories are stored separately.

Each case directory contains the AMARS configuration and copies of the chemistry and radiation settings. Shared data files remain in the input directory. For a launcher that stages files to compute-node storage, pass `--node-jobs-root` for the parent of `case_1`, `case_2`, and so on, and `--node-input-dir` for the staged shared assets. The generated paths are already resolved for the chosen layout.

## v2 experiment settings

- The grid combines 0.5, 1.0, and 1.5 bar CO₂, SO₂ and H₂S sources, five fluxes from `2e8` to `2e16` molecules/cm²/s in two-decade increments, and H₂ on and off. The default aerosol radius is 0.1 µm.
- Starting surface temperatures and Photochem profiles are selected together by CO₂ pressure and H₂ state. In increasing CO₂ pressure order, the three H₂-on temperatures are 261.37, 261.457, and 261.531 K. The H₂-off temperatures are 219.834, 223.121, and 225.763 K.
- The H₂-off lower-boundary pressure is 0.1 Pa by default, written as 1 dyn/cm² in the case YAML. This is a historical experiment setting. `--h2-off-pa` allows a controlled comparison at another pressure.
- The historical eruption shutoff is at 315,400,000 s for `2e16` molecules/cm²/s and 3,154,000,000 s for `2e15`, approximately 10 and 100 model years. At the switch, the Crane loader prepares a second chemistry settings file with a residual source of 10 molecules/cm²/s. The 100-year setting applies when `2e15` is included explicitly.
- Repeat `--radius-um` to select multiple radii. Each selects both the sulfate and elemental sulfur Mie opacity tables for that radius. Repeat `--flux` to replace the default flux list.

The built-in defaults reproduce the scientific settings of Jan31 cases 1 through 60. Case folders are generated with fresh-start flags and paths for the chosen run layout.
