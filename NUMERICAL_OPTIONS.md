# AMARS numerical options

## Photochem version

Use Photochem `0.9.3` with `photochem_clima_data` `0.3.4`. Keep the AMARS network in `filenames.photochem_rxn_file`. Crane takes updated gas thermodynamic fits from the packaged Zahnle mechanism for species that share the legacy reference fit at 298.15 K. It applies Photochem's `make_thermo_continuous` to any remaining discontinuous gas fits and writes the resulting mechanism in `runtime.rundir`. The case's species, reaction rates, particles and saturation data are preserved. The original mechanism file remains available for reproducing earlier runs.

## Runtime controls

Set these controls in the case YAML's existing `runtime` block.

```yaml
runtime:
  photochem_every_steps: 12
  photochem_forecast_max_seconds: 240000
  max_dyn_timestep_seconds: 20000
  bulk_condensation_mass_error_kg_m2: 0.1
  upper_relaxation_layers: 3
  upper_relaxation_factor: 5.0
```

- `photochem_every_steps` defaults to `1`, which runs Photochem on every climate step. A larger integer samples one Photochem solve at a fixed climate profile and applies successive chemistry changes on up to that many climate steps. A new solve starts when the forecast time is used up, the step count is reached, or the chemistry boundary switches. A checkpoint restart starts a new forecast from the restored atmosphere.
- `photochem_forecast_max_seconds` optionally caps each forecast window in simulated seconds. Otherwise the window spans the first climate step's duration times `photochem_every_steps`, up to the end of the run. The window also bounds the climate steps that use it. The every-step chemistry path uses its actual climate step duration.
- `max_dyn_timestep_seconds` is an optional upper limit on each climate step. Leave it unset or use `null` for the existing adaptive rule. AMARS can still take a shorter step to stay within its temperature bounds, finish a forecast window, or reach the end of a run.
- `bulk_condensation_mass_error_kg_m2` optionally limits the climate step near saturation and when the predicted fallout rate changes for `species.bulk_condensate_key`. Supply a positive target in kg/m², or omit it or use `null` to disable the controller. The rate-change limit uses successive predictions and starts applying after the first step of a fresh or restarted run. Use `max_dyn_timestep_seconds` as well if the timing of events within a long step matters.
- `upper_relaxation_layers` is the number of layers at the top of the climate grid whose temperature tendencies are divided by `upper_relaxation_factor` before choosing the dynamics step. The defaults of zero layers and a factor of one disable the slowdown.

Longer chemistry windows change how often Photochem receives temperature and composition updates from AMARS. Compare condensation and surface ice against the every-step solution when selecting a cadence for a new case.
