"""Distribute a sampled, frozen-temperature Photochem solve over climate steps."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from crane_functions import safe_euler_integrate_mixing_ratio
from photochem_utils import (
    load_atmosphere_file,
    run_photochem_onestep_andplot,
    update_photochem_all,
)


class PhotochemForecast:
    def __init__(self, steps_per_solve, max_window_seconds):
        self.steps_per_solve = steps_per_solve
        self.max_window_seconds = max_window_seconds
        self.steps_used = steps_per_solve
        self.settings = None
        self.duration = 0.0
        self.elapsed = 0.0

    def _window_active(self, settings):
        return (
            settings == self.settings
            and self.steps_used < self.steps_per_solve
            and self.duration - self.elapsed > 1e-6
        )

    def timestep_limit(self, settings):
        if self._window_active(settings):
            return self.duration - self.elapsed
        return self.max_window_seconds

    def _sync(self, inputs, dilution):
        update_photochem_all(
            inputs["photo_intermediate_filename"], inputs["atm"], inputs["x_atm_all"],
            inputs["photo_settings_yaml_filename"], inputs["photochem_rxn_file"],
            inputs["pchem_sun_spectrum_file"], dilution, inputs["photo_keys"], inputs["harp_keys"],
        )

    def _start_window(self, inputs, profile, remaining_time):
        dt = inputs["dt_photo"]
        duration = min(dt * self.steps_per_solve, self.max_window_seconds, remaining_time)
        samples = {"times": np.unique(np.r_[dt, np.linspace(duration / 12, duration, 12)])}
        live_profile = Path(inputs["photo_intermediate_filename"])
        with TemporaryDirectory(dir=live_profile.parent) as folder:
            forecast_profile = Path(folder) / "profile.txt"
            shutil.copyfile(live_profile, forecast_profile)
            projected_inputs = dict(
                inputs, photo_intermediate_filename=str(forecast_profile),
                photo_binary_filename=str(Path(folder) / "evolve.bin"), dt_photo=duration,
                pressure_dilution_factor=torch.ones_like(inputs["atm"]["pres"]),
                atm=inputs["atm"].copy(), x_atm_all=inputs["x_atm_all"].copy(),
                forecast_output=samples,
            )
            run_photochem_onestep_andplot(**projected_inputs)

        solution = samples["solution"]
        if not np.allclose(solution["alt"], np.asarray(profile["alt"])[:, None]):
            raise RuntimeError("Photochem forecasting requires a fixed altitude grid")
        self.names = solution["species_names"]
        self.particle_count = samples["particle_count"]
        initial = np.asarray([profile[name] for name in self.names]) * np.asarray(profile["den"])
        self.times = np.r_[0.0, solution["time"]]
        self.trajectory = np.concatenate((initial[..., None], solution["usol"]), axis=-1)
        self.loss = samples["loss_samples"]
        self.production = samples["production_samples"]

        surface_samples = samples["surface_samples"]
        self.flux_species = list(surface_samples[0])
        self.flux_values = np.asarray([
            [sample[name] for name in self.flux_species] for sample in surface_samples
        ])
        trapezoids = np.diff(self.times)[:, None] * (
            self.flux_values[:-1] + self.flux_values[1:]
        ) / 2
        self.flux_integrals = np.vstack((np.zeros(len(self.flux_species)), trapezoids.cumsum(axis=0)))
        self.settings = inputs["photo_settings_yaml_filename"]
        self.duration = duration
        self.elapsed = 0.0
        self.steps_used = 0

    def _sample(self, time):
        time = min(max(time, 0.0), self.times[-1])
        index = min(np.searchsorted(self.times, time, side="right") - 1, len(self.times) - 2)
        offset = time - self.times[index]
        fraction = offset / (self.times[index + 1] - self.times[index])
        density = (1 - fraction) * self.trajectory[..., index] + fraction * self.trajectory[..., index + 1]
        left = self.flux_values[index]
        right = self.flux_values[index + 1]
        exchange = self.flux_integrals[index] + offset * (left + 0.5 * fraction * (right - left))
        loss = (1 - fraction) * self.loss[index] + fraction * self.loss[index + 1]
        production = (1 - fraction) * self.production[index] + fraction * self.production[index + 1]
        return density, exchange, loss, production

    def step(self, inputs, remaining_time):
        atm = inputs["atm"]
        trace = inputs["x_atm_all"]
        self._sync(inputs, inputs["pressure_dilution_factor"])
        profile = load_atmosphere_file(inputs["photo_intermediate_filename"])
        density = np.asarray(profile["den"])
        altitude = profile["alt"]
        if not self._window_active(inputs["photo_settings_yaml_filename"]):
            self._start_window(inputs, profile, remaining_time)

        dt = inputs["dt_photo"]
        start, start_exchange, _, _ = self._sample(self.elapsed)
        end, end_exchange, loss, production = self._sample(self.elapsed + dt)
        before = np.asarray([trace[name].numpy().squeeze() for name in self.names]) * density
        after = np.maximum(before + (end - start), 0.0)
        new_density = density + (after - before)[self.particle_count:].sum(axis=0)
        if not np.all(np.isfinite(new_density) & (new_density > 0)):
            raise RuntimeError("Photochem forecast produced an invalid gas density")
        for key in trace:
            trace[key] = trace[key] * torch.as_tensor(density / new_density)
        for index, name in enumerate(self.names):
            trace[name] = torch.as_tensor(after[index] / new_density).unsqueeze(0)

        atm["pres"] *= torch.as_tensor(np.interp(
            atm["alt"].numpy().squeeze() / 1000, altitude, new_density / density,
        ))
        safe_euler_integrate_mixing_ratio(
            {}, atm, dt, inputs["photo_keys"], inputs["harp_keys"], trace, altitude,
        )
        self._sync(inputs, torch.ones_like(atm["pres"]))
        self.elapsed += dt
        self.steps_used += 1
        flux = dict(zip(self.flux_species, (end_exchange - start_exchange) / dt))
        return altitude, loss, production, new_density, atm, flux
