import yaml
import numpy as np

import torch
from torch import zeros, tensor
from pyharp import (constants,calc_dz_hypsometric)
import matplotlib.pyplot as plt
import re
import glob
import xarray as xr
import os
import math
import netCDF4 as nc
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

from amars_rt import calc_amars_rt, config_amars_rt_init, calc_dTdt, layer2level, Layer2LevelOptions, layer2level_1var, calc_pressure_atm_tensor
from photochem_utils import (
    calc_altitude_profile,
    calc_dxdt,
    config_x_atm_from_photochem,
    load_atmosphere_file,
    modify_atmospheric_parameters,
    run_photochem_init,
    run_photochem_onestep_andplot,
    update_photochem_all,
)
torch.set_default_dtype(torch.float64)

Rgas_SI = 8.314462618  # J/(mol K)
k2ndOrder = 2
k4thOrder = 4
kExtrapolate = 0
kConstant = 1
N_avo = 6.022e23
kb_SI = Rgas_SI/N_avo

STEP_FILE_RE = re.compile(r"_(\d+)\.nc$")


def local_pressure_change_for_layer_mass(mass, temperature, molar_mass, dz):
    """Convert a layer mass-per-area change to local ideal-gas pressure."""
    molar_gas_constant = 8.314462618
    return mass * molar_gas_constant * temperature / (molar_mass * dz)


def layer_mass_for_local_pressure_change(
    pressure_change, temperature, molar_mass, dz
):
    """Return the mass needed to change one layer's partial pressure."""
    molar_gas_constant = 8.314462618
    return pressure_change * molar_mass * dz / (
        molar_gas_constant * temperature
    )


def column_pressure_change_for_mass(mass, gravity):
    """Convert a column mass-per-area change to surface pressure."""
    return mass * gravity


def molecular_flux_to_mass_change(molecular_flux, molar_mass, dt):
    """Convert molecules cm^-2 s^-1 to kg m^-2 over one timestep."""
    molecules_per_square_metre = molecular_flux * 1.0e4 * dt
    return molecules_per_square_metre * molar_mass / N_avo


# Energy-budget helpers
def surface_phase_storage_rate(delta_ice_masses, latent_heats, dt):
    """Return the constant-L approximation to d(-L M_ice)/dt."""
    return -sum(
        delta_mass * latent_heat
        for delta_mass, latent_heat in zip(delta_ice_masses, latent_heats)
    ) / dt


def phase_energy_change_rate(mass_changes, latent_heats_at_events, dt):
    """Return the exact phase-energy rate accumulated at phase-change events."""
    return -sum(
        delta_mass * latent_heat
        for delta_mass, latent_heat in zip(
            mass_changes,
            latent_heats_at_events,
        )
    ) / dt


def phase_state_change_rate(
    old_masses,
    new_masses,
    old_latent_heats,
    new_latent_heats,
    dt,
):
    """Finite difference of the diagnostic state E_phase = -L(T) M."""
    old_energy = -sum(
        mass * latent_heat
        for mass, latent_heat in zip(old_masses, old_latent_heats)
    )
    new_energy = -sum(
        mass * latent_heat
        for mass, latent_heat in zip(new_masses, new_latent_heats)
    )
    return (new_energy - old_energy) / dt


def radiative_column_terms(net_flux_bottom, net_flux_top):
    """Return TOA, atmospheric, and surface inputs for AMARS flux signs."""
    net_flux_toa = -net_flux_top
    atmospheric_input = net_flux_bottom - net_flux_top
    surface_input = -net_flux_bottom
    return net_flux_toa, atmospheric_input, surface_input


def precipitation_temperature_enthalpy_gap(
    condensed_masses,
    latent_heats_at_condensation,
    latent_heats_at_surface,
    dt,
):
    """Energy not closed when precip changes temperature without heat exchange."""
    return sum(
        mass * (latent_condensation - latent_surface)
        for mass, latent_condensation, latent_surface in zip(
            condensed_masses,
            latent_heats_at_condensation,
            latent_heats_at_surface,
        )
    ) / dt


def column_energy_residual(
    net_flux_toa,
    atmospheric_storage,
    surface_sensible_storage,
    surface_phase_storage,
):
    """Return incoming TOA energy minus all modeled energy-storage rates."""
    return (
        net_flux_toa
        - atmospheric_storage
        - surface_sensible_storage
        - surface_phase_storage
    )


def condensation_pair_residual(sensible_gain, latent_energy_released):
    """Return the error in the internal vapor-to-condensate energy transfer."""
    return sensible_gain - latent_energy_released


def external_reservoir_phase_storage_rate(latent_energy_released, dt):
    """Store precipitate phase energy in an unbounded external reservoir."""
    return -latent_energy_released / dt


def add_latent_energy_diagnostics(total, addition):
    """Accumulate diagnostics from another convective-adjustment pass."""
    for name in (
        "sensible_gain",
        "phase_release",
        "convective_mixing_energy_change",
        "convective_clamp_energy",
    ):
        total[name] = total[name] + addition[name]

    for species, energy in addition["phase_release_by_species"].items():
        total["phase_release_by_species"][species] = (
            total["phase_release_by_species"][species] + energy
        )

    total["max_iterations_reached"] |= addition["max_iterations_reached"]


def add_surface_energy_diagnostics(total, addition):
    """Accumulate diagnostics from another surface phase-balance pass."""
    for name in (
        "evaporation_energy",
        "phase_energy_change",
        "precipitation_phase_energy_change",
        "clamp_energy",
    ):
        total[name] = total[name] + addition[name]

    total["external_reservoir_species"].update(
        addition["external_reservoir_species"]
    )


# Checkpoint-restart helpers
def has_step_zero_record(first_tot_time, first_dt):
    """Return whether the first merged record is the initialized step zero."""
    return (
        math.isfinite(first_tot_time)
        and abs(first_tot_time) <= 1.0e-12
        and (
            not math.isfinite(first_dt)
            or abs(first_dt) <= 1.0e-12
        )
    )


def infer_averaged_restart_step(
    num_points,
    merge_step,
    first_tot_time,
    first_dt,
):
    """Infer the completed model step from the number of averaged records."""
    if num_points <= 0:
        raise ValueError("An averaged restart must contain at least one record")
    if merge_step <= 0:
        raise ValueError("merge_step must be positive")

    completed_blocks = int(num_points)
    if has_step_zero_record(first_tot_time, first_dt):
        completed_blocks -= 1
    return max(0, completed_blocks * int(merge_step))


def select_latest_step_candidate(candidates):
    """Select ``(modified_time, step, filename)`` by file age alone."""
    valid = [
        candidate
        for candidate in candidates
        if len(candidate) == 3
        and math.isfinite(float(candidate[0]))
        and float(candidate[0]) >= 0.0
        and int(candidate[1]) >= 0
    ]
    if not valid:
        raise ValueError("No valid individual restart step files")
    return max(valid, key=lambda item: float(item[0]))


def select_newer_step_candidate(candidates, averaged_modified_time):
    """Return the newest step only when it is newer than the averaged file."""
    if not candidates:
        return None
    latest = select_latest_step_candidate(candidates)
    if averaged_modified_time is None or latest[0] > averaged_modified_time:
        return latest
    return None


def missing_restart_fields(variable_names, harp_species):
    """List state variables required for an instantaneous restart."""
    required = {
        "surface_temp",
        "alt",
        "temp",
        "pres",
        *harp_species,
    }
    return sorted(required.difference(variable_names))


def cgs_to_si_pressure(p_cgs):
    return p_cgs * 0.1  # dyn/cm² to Pa

def cgs_to_si_latent(a_cgs):
    return a_cgs * 1e-4  # erg/g to J/kg

def cgs_to_si_density(d_cgs):
    return d_cgs * 1000  # g/cm³ to kg/m³

def cgs_to_si_mu(mu_cgs):
    return mu_cgs * 0.001  # g/mol to kg/mol

#returns everything in SI units
class SaturationData:
    def __init__(self, a_c, b_c, a_v, b_v, a_s, b_s, T_critical, T_triple, T_ref, P_ref, mu):
        self.a_c = a_c
        self.b_c = b_c
        self.a_v = a_v
        self.b_v = b_v
        self.a_s = a_s
        self.b_s = b_s
        self.T_critical = T_critical
        self.T_triple = T_triple
        self.T_ref = T_ref
        self.P_ref = P_ref
        self.mu = mu

    def latent_heat_crit(self, T):
        return self.a_c + self.b_c * T

    def latent_heat_vap(self, T):
        return self.a_v + self.b_v * T

    def latent_heat_sub(self, T):
        return self.a_s + self.b_s * T

    def latent_heat(self, T):
        # NumPy arrays and scalars
        if isinstance(T, np.ndarray) or np.isscalar(T):
            T = np.asarray(T)
            result = np.empty_like(T, dtype=float)
            mask_crit = T >= self.T_critical
            mask_vap = (T > self.T_triple) & (T < self.T_critical)
            mask_sub = T <= self.T_triple

            result[mask_crit] = self.latent_heat_crit(T[mask_crit])
            result[mask_vap] = self.latent_heat_vap(T[mask_vap])
            result[mask_sub] = self.latent_heat_sub(T[mask_sub])
            if result.shape == ():  # scalar input
                return float(result)
            return result

        # PyTorch tensors
        elif isinstance(T, torch.Tensor):
            result = torch.empty_like(T, dtype=torch.float64)
            mask_crit = T >= self.T_critical
            mask_vap = (T > self.T_triple) & (T < self.T_critical)
            mask_sub = T <= self.T_triple

            result[mask_crit] = self.latent_heat_crit(T[mask_crit])
            result[mask_vap] = self.latent_heat_vap(T[mask_vap])
            result[mask_sub] = self.latent_heat_sub(T[mask_sub])
            if result.numel() == 1:
                return result.item()
            return result

        else:
            raise TypeError("T must be a numpy array, torch tensor, or scalar.")

    def integral_fcn(self, A, B, T):
        return -A / T + B * np.log(T)

    def sat_pressure_crit(self, T):
        tmp = (self.integral_fcn(self.a_v, self.b_v, self.T_critical) - self.integral_fcn(self.a_v, self.b_v, self.T_ref)) + \
              (self.integral_fcn(self.a_c, self.b_c, T) - self.integral_fcn(self.a_c, self.b_c, self.T_critical))
        return self.P_ref * np.exp((self.mu / Rgas_SI) * tmp)

    def sat_pressure_vap(self, T):
        tmp = self.integral_fcn(self.a_v, self.b_v, T) - self.integral_fcn(self.a_v, self.b_v, self.T_ref)
        return self.P_ref * np.exp((self.mu / Rgas_SI) * tmp)

    def sat_pressure_sub(self, T):
        tmp = (self.integral_fcn(self.a_v, self.b_v, self.T_triple) - self.integral_fcn(self.a_v, self.b_v, self.T_ref)) + \
              (self.integral_fcn(self.a_s, self.b_s, T) - self.integral_fcn(self.a_s, self.b_s, self.T_triple))
        return self.P_ref * np.exp((self.mu / Rgas_SI) * tmp)

    def sat_pressure(self, T):
        # NumPy arrays and scalars
        if isinstance(T, np.ndarray) or np.isscalar(T):
            T = np.asarray(T)
            result = np.empty_like(T, dtype=float)
            mask_crit = T >= self.T_critical
            mask_vap = (T > self.T_triple) & (T < self.T_critical)
            mask_sub = T <= self.T_triple

            result[mask_crit] = self.sat_pressure_crit(T[mask_crit])
            result[mask_vap] = self.sat_pressure_vap(T[mask_vap])
            result[mask_sub] = self.sat_pressure_sub(T[mask_sub])
            if result.shape == ():  # scalar input
                return float(result)
            return result

        # PyTorch tensors
        elif isinstance(T, torch.Tensor):
            result = torch.empty_like(T, dtype=torch.float64)
            mask_crit = T >= self.T_critical
            mask_vap = (T > self.T_triple) & (T < self.T_critical)
            mask_sub = T <= self.T_triple

            result[mask_crit] = self.sat_pressure_crit(T[mask_crit])
            result[mask_vap] = self.sat_pressure_vap(T[mask_vap])
            result[mask_sub] = self.sat_pressure_sub(T[mask_sub])
            if result.numel() == 1:
                return result.item()
            return result

        else:
            raise TypeError("T must be a numpy array, torch tensor, or scalar.")

class ShomateCp:
    def __init__(self, mu, temperature_ranges, data):
        self.mu = mu  # kg/mol
        self.temperature_ranges = temperature_ranges
        self.data = data

    def cp(self, T):
        """
        Compute cp (J/kg/K) for temperature T (K), supports scalar, numpy array, or torch tensor.
        """
        # Handle PyTorch tensors
        if isinstance(T, torch.Tensor):
            cp_mol = torch.zeros_like(T, dtype=torch.float64)
            t = T / 1000.0
            for i in range(len(self.temperature_ranges) - 1):
                tmin = self.temperature_ranges[i]
                tmax = self.temperature_ranges[i + 1]
                mask = (T >= tmin) & (T < tmax)
                if mask.any():
                    A, B, C, D, E, F, G = self.data[i]
                    cp_mol[mask] = (
                        A + B * t[mask] + C * t[mask] ** 2 + D * t[mask] ** 3 + E / (t[mask] ** 2)
                    )
            return cp_mol / self.mu

        # Handle NumPy arrays and scalars
        else:
            T = np.asarray(T)
            cp_mol = np.zeros_like(T, dtype=float)
            t = T / 1000.0
            for i in range(len(self.temperature_ranges) - 1):
                tmin = self.temperature_ranges[i]
                tmax = self.temperature_ranges[i + 1]
                mask = (T >= tmin) & (T < tmax)
                if np.any(mask):
                    A, B, C, D, E, F, G = self.data[i]
                    cp_mol[mask] = (
                        A + B * t[mask] + C * t[mask] ** 2 + D * t[mask] ** 3 + E / (t[mask] ** 2)
                    )
            return cp_mol / self.mu

class SpeciesInfo:
    def __init__(self, particle_data, species_data_list):
        self.name = particle_data['name']
        self.composition = particle_data.get('composition', {})
        # Convert density to SI (kg/m³)
        self.density = cgs_to_si_density(particle_data.get('density')) if particle_data.get('density') is not None else None
        self.optical_properties = particle_data.get('optical-properties')
        self.formation = particle_data.get('formation')
        self.gas_phase = particle_data.get('gas-phase')
        self.saturation = particle_data.get('saturation', {})
        self.saturation_data = None
        self.cp_model = None

        # Load saturation data if present (from particles)
        sat = self.saturation
        if sat and sat.get('model') == 'LinearLatentHeat':
            params = sat['parameters']
            vap = sat['vaporization']
            sub = sat['sublimation']
            crit = sat['super-critical']
            self.saturation_data = SaturationData(
                a_c=cgs_to_si_latent(crit['a']), b_c=cgs_to_si_latent(crit['b']),
                a_v=cgs_to_si_latent(vap['a']), b_v=cgs_to_si_latent(vap['b']),
                a_s=cgs_to_si_latent(sub['a']), b_s=cgs_to_si_latent(sub['b']),
                T_critical=params['T-critical'],
                T_triple=params['T-triple'],
                T_ref=params['T-ref'],
                P_ref=cgs_to_si_pressure(params['P-ref']),
                mu=cgs_to_si_mu(params['mu'])
            )

        # Find matching species thermo data by name (from species)
        matching_species = None
        for s in species_data_list:
            if s['name'] == self.gas_phase or s['name'] == self.name:
                matching_species = s
                break
        if matching_species and "thermo" in matching_species:
            thermo = matching_species["thermo"]
            if thermo.get("model", "").lower() == "shomate":
                temperature_ranges = thermo["temperature-ranges"]
                shomate_data = thermo["data"]
                # Try to get mu from composition, then from saturation parameters
                mu = cgs_to_si_mu(matching_species.get("mu", 0))
                if mu == 0 and "saturation" in particle_data and "parameters" in particle_data["saturation"]:
                    mu = cgs_to_si_mu(particle_data["saturation"]["parameters"]["mu"])
                self.cp_model = ShomateCp(mu, temperature_ranges, shomate_data)

    def cp(self, T):
        if self.cp_model is not None:
            return self.cp_model.cp(T)
        else:
            raise ValueError(f"No cp model available for species {self.name}")

    def __repr__(self):
        return (f"SpeciesInfo(name={self.name!r}, composition={self.composition!r}, density={self.density!r}, "
                f"optical_properties={self.optical_properties!r}, formation={self.formation!r}, "
                f"gas_phase={self.gas_phase!r}, saturation_data={self.saturation_data is not None}, "
                f"cp_model={self.cp_model is not None})")

def load_all_particle_info(yaml_filename):
    with open(yaml_filename, "r") as f:
        data = yaml.safe_load(f)

    species_list = data.get('species', [])
    particle_dict = {}

    for particle in data.get('particles', []):
        name = particle.get('name')
        if not name:
            continue  # skip unnamed particles
        particle_dict[name] = SpeciesInfo(particle, species_list)

    return particle_dict

def load_particle_info(particle_name, yaml_filename):
    with open(yaml_filename, "r") as f:
        data = yaml.safe_load(f)
    # Find the particle
    particle = None
    for p in data['particles']:
        if p['name'] == particle_name:
            particle = p
            break
    if particle is None:
        raise ValueError(f"Particle '{particle_name}' not found in {yaml_filename}")
    # Pass the full species list for cp lookup
    return SpeciesInfo(particle, data.get('species', []))

#right now we don't use this function. if you do, just make sure you change the default of mu = 74 if we cant find it
def compute_molecules_per_particle(yaml_filename, radius_dict):
    particle_info_dict = load_all_particle_info(yaml_filename)
    result = {}

    for name, info in particle_info_dict.items():
        if name not in radius_dict:
            raise ValueError(f"No radius provided for particle '{name}'")

        radius = radius_dict[name]
        density = info.density  # kg/m³
        # Try to get mu in kg/mol
        if info.saturation_data is not None and hasattr(info.saturation_data, "mu"):
            mu = info.saturation_data.mu
        else:
            mu = 74e-3  # default: 74 g/mol → 0.074 kg/mol, for HCaer1 which is what we're missing it for

        molecules_per_particle = (
            (4.0 / 3.0) * np.pi * (radius ** 3) * density * (1 / mu) * N_avo
        )

        result[name] = molecules_per_particle

    return result

def make_radius_dict(yaml_filename, particles_with_new_radius, default_aero_radius, aero_new_radius):

    particle_info_dict = load_all_particle_info(yaml_filename)

    particles_with_new_radius = [p[:-2] if p.endswith("_r") else p for p in particles_with_new_radius]

    CM_TO_M = 1e-2

    radius_dict = {}
    for name in particle_info_dict.keys():
        if name in particles_with_new_radius:
            radius_dict[name] = aero_new_radius * CM_TO_M
        else:
            radius_dict[name] = default_aero_radius * CM_TO_M

    return radius_dict

def init_rates(x_atm_all, photo_binary_filename, photo_intermediate_filename, atm, options, pchem_species_dict, harp_species_dict, dt_photo, shared, do_plot, photo_settings_yaml_filename, aero_opacity_files_list, condensate_harp_key, aero_new_radius, CIA_tempgrid, rt_settings_yaml_filename, photochem_rxn_file, cond_pchem_name, case_name, species_ids, cia_opacity_files_list, gen_new_cia_cktables):
    #photo_dens, cond_loss, cond_production = run_photochem_init(x_atm_all, options, photo_binary_filename, photo_intermediate_filename, atm, dt_photo, do_plot, photo_settings_yaml_filename, photochem_rxn_file, cond_pchem_name)
    #config_x_atm_from_photochem(atm, photo_intermediate_filename, pchem_species_dict, harp_species_dict)
    rad, bc, species_mol_weights = config_amars_rt_init(atm, options, aero_opacity_files_list, aero_new_radius, CIA_tempgrid, rt_settings_yaml_filename, case_name, species_ids, cia_opacity_files_list, gen_new_cia_cktables)

    '''
    dxdt_dict = calc_dxdt(
        photo_dens,
        photo_binary_filename,
        photo_intermediate_filename,
        dt_photo
    )

    netflux, downward_flux, upward_flux = calc_amars_rt(rad, atm, bc, options, condensate_harp_key)

    dTdt_atm, dTdt_surf = calc_dTdt(
        netflux=netflux,
        downward_flux=downward_flux,
        atm=atm,
        bc=bc,
        options=options,
        shared=shared
    )
    '''

    #return dxdt_dict, dTdt_atm, dTdt_surf, rad, bc, cond_loss, cond_production
    return rad, bc, species_mol_weights

def safe_euler_integrate_mixing_ratio(dxdt_dict, atm, dt_dyn, photo_keys, harp_keys, x_atm_all, photo_alt_grid):

    # 1. Update all mixing ratios in x_atm_all
    for key in x_atm_all:
        if key in dxdt_dict:
            #x_atm_all[key] += dxdt_dict[key] * dt_dyn
            #FIXME cmetz dirty fix, directly set the mole frac to just be the new mixing ratio
            x_atm_all[key] = dxdt_dict[key]
            # Ensure non-negative
            x_atm_all[key] = torch.clamp(x_atm_all[key], min=1e-40)

    for photo_key, harp_key in zip(photo_keys, harp_keys):
        if photo_key in x_atm_all and harp_key in atm:
            interpolated_values = np.interp(
                (atm["alt"]/1e3).squeeze().cpu().numpy(),
                photo_alt_grid,
                x_atm_all[photo_key].squeeze().cpu().numpy()
            )
            atm[harp_key] = torch.tensor(interpolated_values).unsqueeze(0)  # shape [1, nlyr]
        else:
            print(f"Warning: {photo_key} or {harp_key} not found in dxdt_dict or atm.")
    return x_atm_all, atm

class PhotochemForecast:
    """Distribute one sampled Photochem solve over multiple climate steps."""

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


def safe_euler_integrate_temperature(dTdt_atm, dTdt_surf, atm, bc, dt_dyn, options, dyn_T_cutoff, Tmin, Tmax):
    temp_before = atm["temp"].clone()
    rho_before = (
        atm["pres"] * options.mean_mol_weight
        / (Rgas_SI * temp_before)
    )
    rho_rt_before = torch.clamp(rho_before, min=options.rho_rt_cutoff)
    heat_capacity_per_area = (
        options.cp[0:1, :] * rho_rt_before * atm["dz"]
    )

    temp_proposed = temp_before + dTdt_atm * dt_dyn
    atm["temp"] = temp_proposed

    if torch.any(atm["temp"] < Tmin):
        print(f"Warning: Atmospheric temperature was clamped to a minimum of {Tmin} K")
    if torch.any(atm["temp"] > Tmax):
        print(f"Warning: Atmospheric temperature was clamped to a maximum of {Tmax} K")
    atm["temp"] = torch.clamp(atm["temp"], min=Tmin, max=Tmax)

    planned_energy = torch.sum(
        heat_capacity_per_area * (temp_proposed - temp_before)
    )
    applied_energy = torch.sum(
        heat_capacity_per_area * (atm["temp"] - temp_before)
    )
    radiative_temperature_diagnostics = {
        "planned_sensible_energy": planned_energy,
        "applied_sensible_energy": applied_energy,
        "clamp_energy": applied_energy - planned_energy,
    }
    return atm, bc, radiative_temperature_diagnostics

def init_from_file(photo_filename, options, z_levels_km, condensate_harp_key, pchem_keys, harp_keys):
    """
    Initialize atmospheric state from a photochem file.

    Args:
        photo_filename (str): Path to the photochem file.
        options: harp model options object with .nspecies attribute.

    """
    chem_atmosphere_data = load_atmosphere_file(photo_filename)

    # Get pressure and temperature from the saved physical state.
    file_temp = np.array(chem_atmosphere_data["temp"])   # in K
    file_pressure = np.array(chem_atmosphere_data["press"]) * 1.0e5
    file_alt = np.array(chem_atmosphere_data["alt"])

    # Create harp model altitude grid (in meters)
    alt = torch.linspace(file_alt[0]*1e3, file_alt[-1]*1e3, options.nlyr, dtype=torch.float64)
    alt = alt.unsqueeze(0).expand(options.ncol, -1).contiguous()

    z_levels_rt = torch.linspace(z_levels_km[0]*1e3, z_levels_km[-1]*1e3, options.nlyr + 1, dtype=torch.float64)
    dz_between_levels = z_levels_rt[1:] - z_levels_rt[:-1]  # shape: [nlyr]

    # Interpolate temperature onto model grid (convert alt to km for interpolation)
    interp_temp = np.interp(
        (alt[0].cpu().numpy() / 1e3),
        file_alt,
        file_temp
    )
    temp = torch.tensor(interp_temp, dtype=torch.float64).unsqueeze(0).expand(options.ncol, -1).contiguous()

    # Initialize xfrac as zeros, will be filled in later in program
    #xfrac = torch.zeros((options.ncol, options.nlyr, options.nspecies), dtype=torch.float64)
    xfrac = torch.zeros((options.ncol, options.nlyr), dtype=torch.float64)

    # Build atm dictionary (species order must match your convention)
    atm = {
        "alt": alt,
        "dz": dz_between_levels,
        "temp": temp,
    }
    species_ids = {}

    for pchem_key, harp_key in zip(pchem_keys, harp_keys):
        # Perform interpolation to match the harp pressure grid
        interpolated_values = np.interp(
            atm["alt"].squeeze().cpu().numpy(),
            file_alt * 1e3,  # convert km to m
            np.array(chem_atmosphere_data[pchem_key]) 
        )

        # Save the interpolated values to atm[harp_key]
        atm[harp_key] = torch.tensor(interpolated_values).unsqueeze(0)

    for i, (pchem_key, harp_key) in enumerate(zip(pchem_keys, harp_keys)):

        # Perform interpolation to match the harp pressure grid
        interpolated_values = np.interp(
            atm["alt"].squeeze().cpu().numpy(),
            file_alt * 1e3,  # convert km to m
            np.array(chem_atmosphere_data[pchem_key]) 
        )

        # Save the interpolated values to atm[harp_key]
        atm[harp_key] = torch.tensor(interpolated_values).unsqueeze(0)
        
        # Assign the enumerated species_id 'i' using the harp_key
        species_ids[harp_key] = i

    pressure = np.interp(
        atm["alt"].squeeze().cpu().numpy(),
        file_alt * 1.0e3,
        file_pressure,
    )
    atm["pres"] = torch.tensor(pressure).unsqueeze(0)

    # Build x_atm_all dict with all species (excluding non-mixing ratio keys)
    exclude_keys = {"alt", "press", "den", "temp", "eddy"}
    x_atm_all = {}
    for key in chem_atmosphere_data:
        if key not in exclude_keys and not key.endswith("_r"):
            x_atm_all[key] = torch.tensor(chem_atmosphere_data[key], dtype=torch.float64).unsqueeze(0).expand(options.ncol, -1).contiguous()

    return temp, alt, xfrac, atm, x_atm_all, species_ids

#Tprime = new_temps
#T0 = atm["temp"]
#calculates the change in latent heat due to a temperature change, assuming the parcel is saturated
#this function is not used right now, we use the moist ALR to account for latent heat changes
def calc_latent_heat_dT(condensate_properties, Tprime, atm, options):
    T0 = atm["temp"]
    svp0 = condensate_properties.saturation_data.sat_pressure(T0)
    rho_sat0 = (svp0 * condensate_properties.saturation_data.mu) / (Rgas_SI * T0)  # partial density of the species in the parcel
    latent_heat0 = condensate_properties.saturation_data.latent_heat(T0)
    svp_prime = condensate_properties.saturation_data.sat_pressure(Tprime)
    rho_sat_prime = (svp_prime * condensate_properties.saturation_data.mu) / (Rgas_SI * Tprime)  # partial density of the species in the parcel at T'
    latent_heat_prime = condensate_properties.saturation_data.latent_heat(Tprime)
    rho_atm = (atm["pres"]*options.mean_mol_weight)/ (Rgas_SI * Tprime)  # density of the atmosphere
    return (latent_heat0 * rho_sat0 - latent_heat_prime * rho_sat_prime) / (rho_atm * options.cp)

#calculate the precipitation rate falling out of the column
#k_cond in photochem should be set so that the vp0 follows the SVP(T0) (rh=1)
#then we assume all precip falls out to bring the parcel to the SVP(Tprime)
def calc_precip_rate(atm, new_temps, options, condensate_properties, dt_dyn, indices_where_cooling, condensate_harp_key, rh_condensation):
    dz = atm["dz"]
    vp0 = atm[condensate_harp_key] * atm['pres'] #use the real vapor pressure that the condensate was at, don't assume saturation
    rho_sat0 = (vp0 * condensate_properties.saturation_data.mu) / (Rgas_SI * atm["temp"])  # partial density of the species in the parcel
    svp_prime = rh_condensation * condensate_properties.saturation_data.sat_pressure(new_temps) # we use damp condensation, not rh=1 by default
    rho_sat_prime = (svp_prime * condensate_properties.saturation_data.mu) / (Rgas_SI * new_temps)  # partial density of the species in the parcel at T'
    amd_layer = (rho_sat0 - rho_sat_prime) * dz #amd = aerial mass density kg/m^2
    amd_accumulated = 0
    
    if indices_where_cooling.numel() > 0:
        for i in indices_where_cooling:
            if amd_layer[0, i] > 0: #only add if condensation occured, meaning that the temp got low enough to condense
                amd_accumulated += amd_layer[0, i]
                atm[condensate_harp_key][0, i] = svp_prime[0, i]/atm['pres'][0, i]

    return amd_accumulated / (condensate_properties.density * dt_dyn), amd_layer  #precip rate in liquid layer meters/s

#calculate the precipitation rate falling out of the column
#k_cond in photochem should be set so that the vp0 follows the SVP(T0) (rh=1)
#then we assume all precip falls out to bring the parcel to the SVP(Tprime)
#we follow Manabe and Wethereld (1967) for the convective adjustment algorithm
def do_convective_adjustment(atm, options, all_condensate_properties, dt_dyn, all_condensate_harp_keys, dTdt_rad, rh_condensation, Tmin, Tmax, bulk_condensate_key, pchem_k_cond, pchem_smooth_factor, kzz, main_condensate_key, main_condensate_properties, atm_before_rad_heating, harp_species_dict, pressure_dilution_factor, cp_model_list, species_mol_weights):
    tolerance = 1.01 # to avoid numerical issues
    
    # 1. Update to use CP and fetch both dry and moist profiles
    cp_dry = options.cp[0:1, :]
    dry_lapse_rate = options.grav / cp_dry
    
    cp_moist = options.cp[1:2, :] 
    moist_lapse_rate = options.grav / cp_moist

    dz_btwn_levels = atm["dz"]
    l2l = Layer2LevelOptions(order=k2ndOrder)
    dz_btwn_layers = atm["alt"][0, 1:] - atm["alt"][0, :-1]
    
    new_temps = atm["temp"].clone()
    dTdz_btwn_layers = torch.zeros_like(atm["temp"][:, :-1])

    dry_lr_btwn = layer2level(dz_btwn_levels, dry_lapse_rate, l2l)[:, 1:-1]
    moist_lr_btwn = layer2level(dz_btwn_levels, moist_lapse_rate, l2l)[:, 1:-1]

    # Initialize accumulators for total precipitation over all loop iterations
    total_precip_rates = [0.0 for _ in all_condensate_harp_keys]
    total_amd_layers = [torch.zeros_like(new_temps) for _ in all_condensate_harp_keys]
    dTdt_latent_net = torch.zeros_like(new_temps)
    latent_energy_diagnostics = {
        "sensible_gain": torch.zeros((), dtype=new_temps.dtype, device=new_temps.device),
        "phase_release": torch.zeros((), dtype=new_temps.dtype, device=new_temps.device),
        "convective_mixing_energy_change": torch.zeros(
            (), dtype=new_temps.dtype, device=new_temps.device
        ),
        "convective_clamp_energy": torch.zeros(
            (), dtype=new_temps.dtype, device=new_temps.device
        ),
        "max_iterations_reached": False,
        "phase_release_by_species": {
            key: torch.zeros((), dtype=new_temps.dtype, device=new_temps.device)
            for key in all_condensate_harp_keys
        },
    }

    target_lapse_rate = torch.zeros_like(dTdz_btwn_layers)
    bulk_condensate_dP_bottom = 0

    do_again = True
    ntries = 0
    max_ntries = 100

    while do_again and ntries < max_ntries:
        plevels = layer2level(dz_btwn_levels, atm['pres'], l2l)

        threshold = 1.0 if main_condensate_key == "x" + bulk_condensate_key else rh_condensation
        vp = atm[main_condensate_key][0, :-1] * atm['pres'][0, :-1]
        svp = main_condensate_properties.saturation_data.sat_pressure(new_temps[0, :-1])
        rh = vp / svp

        #take moist lapserate in grid cells where rh> threshold, dry elsewhere
        target_lapse_rate[0, :] = torch.where(
            rh >= threshold,
            moist_lr_btwn[0, :],
            dry_lr_btwn[0, :]
        )

        # --- STEP 2: Convective Mixing ---
        for k in range(options.nlyr - 1):
            dp_k = plevels[0, k] - plevels[0, k + 1]
            dp_kplus1 = plevels[0, k + 1] - plevels[0, k + 2]
            if dp_k < 1e-6 or dp_kplus1 < 1e-6:
                continue

            dTdz_btwn_layers[0, k] = (new_temps[0, k] - new_temps[0, k + 1]) / dz_btwn_layers[k]

            if dTdz_btwn_layers[0, k] > target_lapse_rate[0, k] * tolerance:
                temp_k_before = new_temps[0, k].clone()
                temp_kplus1_before = new_temps[0, k + 1].clone()

                # Use cp_dry for the mass/energy weighting of the adjustment
                new_temps[0, k + 1] = (
                    cp_dry[0, k] * dp_k * (new_temps[0, k] - target_lapse_rate[0, k] * dz_btwn_layers[k])
                    + cp_dry[0, k + 1] * dp_kplus1 * new_temps[0, k + 1]
                ) / (cp_dry[0, k] * dp_k + cp_dry[0, k + 1] * dp_kplus1)
                
                new_temps[0, k] = new_temps[0, k + 1] + target_lapse_rate[0, k] * dz_btwn_layers[k]

                temp_k_proposed = new_temps[0, k].clone()
                temp_kplus1_proposed = new_temps[0, k + 1].clone()
                latent_energy_diagnostics[
                    "convective_mixing_energy_change"
                ] += (
                    cp_dry[0, k] * dp_k
                    * (temp_k_proposed - temp_k_before)
                    + cp_dry[0, k + 1] * dp_kplus1
                    * (temp_kplus1_proposed - temp_kplus1_before)
                ) / options.grav

                if new_temps[0, k + 1] < Tmin or new_temps[0, k + 1] > Tmax:
                    print(f"Warning (conv adj): temp at layer {k+1} clamped")
                if new_temps[0, k] < Tmin or new_temps[0, k] > Tmax:
                    print(f"Warning (conv adj): temp at layer {k} clamped")
                new_temps[0, k + 1].clamp_(min=Tmin, max=Tmax)
                new_temps[0, k].clamp_(min=Tmin, max=Tmax)
                latent_energy_diagnostics["convective_clamp_energy"] += (
                    cp_dry[0, k] * dp_k
                    * (new_temps[0, k] - temp_k_proposed)
                    + cp_dry[0, k + 1] * dp_kplus1
                    * (new_temps[0, k + 1] - temp_kplus1_proposed)
                ) / options.grav
                
        # --- STEP 3: Condensation and Latent Heat ---
        # Restricted to layers that cooled relative to the start of the timestep
        options.cp, options.mean_mol_weight = calc_cp(cp_model_list, atm, species_mol_weights, harp_species_dict, bulk_condensate_key, main_condensate_key)
        iter_precip_rates, iter_amd_layers, dT_latent, rh_condensates, pressure_dilution_factor, iter_bulk_condensate_dP_bottom, iter_latent_energy = calc_precip_rates(
            atm, new_temps[0, :].unsqueeze(0), options, all_condensate_properties,
            dt_dyn, all_condensate_harp_keys, rh_condensation,
            bulk_condensate_key, pchem_k_cond, pchem_smooth_factor, kzz,
            harp_species_dict, pressure_dilution_factor
        )
        bulk_condensate_dP_bottom += iter_bulk_condensate_dP_bottom
        latent_energy_diagnostics["sensible_gain"] += iter_latent_energy["sensible_gain"]
        latent_energy_diagnostics["phase_release"] += iter_latent_energy["phase_release"]
        for key in all_condensate_harp_keys:
            latent_energy_diagnostics["phase_release_by_species"][key] += (
                iter_latent_energy["phase_release_by_species"][key]
            )

        for i in range(len(all_condensate_harp_keys)):
            total_precip_rates[i] += iter_precip_rates[i]
            total_amd_layers[i] += iter_amd_layers[i]

        new_temps += dT_latent
        dTdt_latent_net += dT_latent
        
        atm["pres"] = (atm["pres"]/atm["temp"][0, :]) * new_temps[0, :]
        atm["temp"][0, :] = new_temps[0, :]
        # --- STEP 4: Final Stability Check ---
        # This is the sole trigger for looping again.
        do_again = False 
        for k in range(options.nlyr - 1):
            dTdz_btwn_layers[0, k] = (new_temps[0, k] - new_temps[0, k + 1]) / dz_btwn_layers[k]
            
            if dTdz_btwn_layers[0, k] > target_lapse_rate[0, k] * tolerance:
                do_again = True
                
        ntries += 1
        if ntries >= max_ntries:
            print("Warning: Maximum number of iterations reached in convective adjustment")
            latent_energy_diagnostics["max_iterations_reached"] = True

    dTdt_latent_net = dTdt_latent_net / dt_dyn
    #we don't even care about updating the pressure after convective adjustment because photochem handles the pressure next and it doesn't even read in pressure from the file

    return (
        atm,
        total_precip_rates,
        total_amd_layers,
        dTdt_latent_net,
        rh_condensates,
        pressure_dilution_factor,
        bulk_condensate_dP_bottom,
        latent_energy_diagnostics,
    )






def condensed_mass_at_temperature(temperature, saturation, target_rh, vapor_density, dz, alpha):
    saturation_density = (
        target_rh * saturation.sat_pressure(temperature) * saturation.mu
        / (Rgas_SI * temperature)
    )
    return ((vapor_density - saturation_density) * dz).clamp_min(0.0) * alpha


def solve_condensation_temperature(
    initial_temperature, saturation, target_rh, vapor_density, dz,
    heat_capacity, alpha, active_mask, condensate_key,
):
    """Balance latent release and sensible warming in each condensing layer."""
    def residual(temperature):
        mass = condensed_mass_at_temperature(
            temperature, saturation, target_rh, vapor_density, dz, alpha,
        )
        latent_warming = saturation.latent_heat(temperature) * mass / heat_capacity
        return temperature - initial_temperature - latent_warming

    temperature = initial_temperature
    error = residual(temperature)
    # The residual is divided by layer heat capacity. The absolute tolerance
    # is in kelvin and the relative tolerance scales with the sensible warming.
    absolute_tolerance = 1e-6
    relative_tolerance = 1e-7
    invalid_initial_error = ~torch.isfinite(error) | (error > absolute_tolerance)
    if (active_mask & invalid_initial_error).any():
        raise RuntimeError(f"Invalid initial condensation energy residual for {condensate_key}")
    unresolved = active_mask & (error.abs() > absolute_tolerance)
    if not unresolved.any():
        return temperature

    # Expand from the initial temperature until the residual changes sign.
    # A frost point at fixed vapor pressure does not bound this solve, since
    # the condensed mass depends on vapor density.
    lower = initial_temperature
    span = torch.where(unresolved, (-error).clamp_max(16.0), 0.0)
    for _ in range(32):
        upper = initial_temperature + span
        upper_error = residual(upper)
        if (unresolved & ~torch.isfinite(upper_error)).any():
            raise RuntimeError(f"Nonfinite condensation energy residual for {condensate_key}")
        needs_expansion = unresolved & (upper_error < 0)
        if not needs_expansion.any():
            break
        span = torch.where(needs_expansion, 2 * span, span)
    else:
        raise RuntimeError(f"Could not bracket condensation energy equilibrium for {condensate_key}")

    for iteration in range(90):
        lower = torch.where(unresolved & (error < 0), temperature, lower)
        upper = torch.where(unresolved & (error >= 0), temperature, upper)
        trial = (lower + upper) / 2
        # Periodic bisection guarantees progress. For Newton, sample toward
        # the interior so the derivative stays local as the bracket narrows.
        if iteration % 3 != 2:
            nearby = torch.where(
                error < 0, torch.minimum(upper, temperature + 0.01),
                torch.maximum(lower, temperature - 0.01),
            )
            slope = (residual(nearby) - error) / (nearby - temperature)
            newton = temperature - error / slope
            inside_bracket = torch.isfinite(newton) & (newton > lower) & (newton < upper)
            trial = torch.where(inside_bracket, newton, trial)
        temperature = torch.where(unresolved, trial, temperature)
        error = residual(temperature)
        if (unresolved & ~torch.isfinite(error)).any():
            raise RuntimeError(f"Nonfinite condensation energy residual for {condensate_key}")
        tolerance = absolute_tolerance + relative_tolerance * (temperature - initial_temperature)
        unresolved = unresolved & (error.abs() > tolerance)
        if not unresolved.any():
            return temperature

    max_error = error[unresolved].abs().max().item()
    raise RuntimeError(
        f"Condensation energy equilibrium did not converge for {condensate_key} "
        f"(maximum residual divided by heat capacity: {max_error:.3g} K)"
    )


def calc_precip_rates(
    atm, new_temps, options, all_condensate_properties, dt_dyn,
    all_condensate_harp_keys, rh_condensation, bulk_condensate_key,
    pchem_k_cond, pchem_smooth_factor, kzz,
    harp_species_dict, pressure_dilution_factor=None
):
    precip_rates = []
    amd_layers = []
    rh_condensates = []

    kzz = kzz / 10000.0
    total_dT_latent = torch.zeros_like(new_temps)
    latent_energy_diagnostics = {
        "sensible_gain": torch.zeros((), dtype=new_temps.dtype, device=new_temps.device),
        "phase_release": torch.zeros((), dtype=new_temps.dtype, device=new_temps.device),
        "phase_release_by_species": {
            key: torch.zeros((), dtype=new_temps.dtype, device=new_temps.device)
            for key in all_condensate_harp_keys
        },
    }

    if pressure_dilution_factor is None:
        pressure_dilution_factor = torch.ones_like(atm["pres"])

    delta_pressure_layers = torch.zeros_like(new_temps)

    cp_dry = options.cp[0:1, :]

    # Pressure loss seen at the bottom from bulk-condensate removal.
    bulk_condensate_dP_bottom = torch.zeros_like(atm["pres"][..., 0])

    for condensate_harp_key, condensate_properties in zip(all_condensate_harp_keys, all_condensate_properties):
        dz = atm["dz"]

        # A previous condensate may already have changed the pressure.
        rho_air = atm["pres"] * options.mean_mol_weight / (Rgas_SI * atm["temp"])
        air_mass_per_area = rho_air * dz

        vp0 = atm[condensate_harp_key] * atm["pres"]
        rho_sat0 = (vp0 * condensate_properties.saturation_data.mu) / (Rgas_SI * atm["temp"])

        rh = vp0 / condensate_properties.saturation_data.sat_pressure(atm["temp"])

        if condensate_harp_key == "x" + bulk_condensate_key:
            svp_prime = 1.0 * condensate_properties.saturation_data.sat_pressure(new_temps)
            alpha = calc_alpha(
                atm["temp"][0, :], options.mean_mol_weight, options.grav,
                kzz, rh, 1.0, pchem_k_cond, pchem_smooth_factor, dt_dyn
            )
        else:
            svp_prime = rh_condensation * condensate_properties.saturation_data.sat_pressure(new_temps)
            alpha = calc_alpha(
                atm["temp"][0, :], options.mean_mol_weight, options.grav,
                kzz, rh, rh_condensation, pchem_k_cond, pchem_smooth_factor, dt_dyn
            )

        rho_sat_prime = (svp_prime * condensate_properties.saturation_data.mu) / (Rgas_SI * new_temps)

        theoretical_amd = (rho_sat0 - rho_sat_prime) * dz
        amd_layer = torch.zeros_like(theoretical_amd)
        amd_accumulated = 0.0

        active_mask = (theoretical_amd > 0) & (vp0 > svp_prime)

        if active_mask.any():
            target_rh = (
                1.0
                if condensate_harp_key == "x" + bulk_condensate_key
                else rh_condensation
            )
            saturation = condensate_properties.saturation_data
            final_equilibrium_temp = solve_condensation_temperature(
                new_temps, saturation, target_rh, rho_sat0, dz,
                cp_dry * air_mass_per_area, alpha, active_mask, condensate_harp_key,
            )
            condensed_mass = condensed_mass_at_temperature(
                final_equilibrium_temp, saturation, target_rh, rho_sat0, dz, alpha,
            )
            mass_condensed_actual = torch.where(
                active_mask, condensed_mass, torch.zeros_like(condensed_mass),
            )

            amd_accumulated = mass_condensed_actual.sum().item()
            amd_layer = mass_condensed_actual

            latent_heat_actual = saturation.latent_heat(final_equilibrium_temp)
            temperature_gain = torch.where(
                active_mask,
                final_equilibrium_temp - new_temps,
                torch.zeros_like(new_temps),
            )
            species_phase_release = torch.sum(
                latent_heat_actual * mass_condensed_actual
            )
            latent_energy_diagnostics["phase_release"] += species_phase_release
            latent_energy_diagnostics["phase_release_by_species"][
                condensate_harp_key
            ] += species_phase_release
            latent_energy_diagnostics["sensible_gain"] += torch.sum(
                cp_dry * air_mass_per_area * temperature_gain
            )

            rho_vapor_actual = rho_sat0 - (mass_condensed_actual / dz)
            # Pressure is rescaled to the adjusted temperature at the end of
            # this iteration. Express the new vapor density at the current
            # temperature here so latent warming is applied exactly once.
            vp_actual = (
                rho_vapor_actual * Rgas_SI * atm["temp"]
                / condensate_properties.saturation_data.mu
            )

            # Each level feels condensate removed there and at every level above.
            deltaP_local = -mass_condensed_actual * options.grav
            deltaP_profile = torch.flip(
                torch.cumsum(torch.flip(deltaP_local, dims=[-1]), dim=-1),
                dims=[-1]
            )

            delta_pressure_layers = delta_pressure_layers + deltaP_profile

            P_old = atm["pres"].clone()
            P_new = torch.clamp(P_old + deltaP_profile, min=1e-20)

            layer_dilution = P_old / P_new
            pressure_dilution_factor = pressure_dilution_factor * layer_dilution

            # Later condensates in this call must see the new pressure.
            atm["pres"] = P_new

            for key in harp_species_dict:
                atm[key] = atm[key] * layer_dilution

            atm[condensate_harp_key] = torch.where(
                active_mask,
                vp_actual / P_new,
                atm[condensate_harp_key]
            )

            total_dT_latent = torch.where(
                active_mask,
                total_dT_latent + (final_equilibrium_temp - new_temps),
                total_dT_latent
            )

            if condensate_harp_key == "x" + bulk_condensate_key:
                bulk_condensate_dP_bottom = bulk_condensate_dP_bottom + deltaP_profile[..., 0]

        precip_rates.append(amd_accumulated / (condensate_properties.density * dt_dyn))
        amd_layers.append(amd_layer)
        rh_condensates.append(rh)

    return (
        precip_rates,
        amd_layers,
        total_dT_latent,
        rh_condensates,
        pressure_dilution_factor,
        bulk_condensate_dP_bottom,
        latent_energy_diagnostics,
    )

'''
def plot_outputs(filename, window_size, first_indices_to_skip):
    # Load the data
    df = pd.read_csv(filename)
    time_hr = df["tot_time [s]"] / 3600.0  # Convert seconds to hours
    precip_mmhr = df["precip_rate [m/s]"] * 3600.0 * 1000.0  # Convert m/s to mm/hr
    btemp = df["surface_temp [K]"]

    # Compute moving average
    precip_ma = precip_mmhr.rolling(window=window_size, center=True, min_periods=1).mean()

    # Plot
    fig, ax1 = plt.subplots(figsize=(20, 5))

    ax1.plot(time_hr[first_indices_to_skip:], precip_mmhr[first_indices_to_skip:], label="Raw Precip Rate", alpha=0.5, color='tab:blue')
    ax1.plot(time_hr[first_indices_to_skip:], precip_ma[first_indices_to_skip:], label=f"Precip MA (window={window_size})", linewidth=2, color='tab:cyan')
    ax1.set_xlabel("Time (hr)")
    ax1.set_ylabel("Precipitation Rate (mm/hr)", color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    # Add surface temperature on a secondary y-axis
    ax2 = ax1.twinx()
    ax2.plot(time_hr[first_indices_to_skip:], btemp[first_indices_to_skip:], label="Surface Temp (K)", color='tab:red')
    ax2.set_ylabel("Surface Temperature (K)", color='tab:red')
    ax2.tick_params(axis='y', labelcolor='tab:red')
    ax2.legend(loc="upper right")

    #for ax in (ax1, ax2):
        #ax.set_xlim(time_hr.iloc[first_indices_to_skip], time_hr.iloc[-1])
        #ax.set_xlim(0, 35000)

    plt.title("Precipitation Rate and Surface Temperature vs Time")
    plt.tight_layout()
    plt.savefig('precip_btemp_plot.png')
    plt.clf()

class AtmHistoryAccessor:
    def __init__(self, df, atm_col="atm(pres [Pa], temp [K], xfrac [mol/mol])"):
        self.atm_strings = df[atm_col]
        self._cache = {}

    def __getitem__(self, idx):
        if idx not in self._cache:
            # Only allow 'tensor' and 'torch' in eval's globals for safety
            self._cache[idx] = eval(self.atm_strings.iloc[idx], {"tensor": torch.tensor, "torch": torch, "__builtins__": {}})
        return self._cache[idx]

'''
def parse_tensor_string(tensor_str):
    # This regex matches floats, including scientific notation (e.g., 1.23e-10)
    numbers = re.findall(r'[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+(?:[eE][-+]?\d+)?', tensor_str)
    arr = np.array([float(x) for x in numbers])
    return arr

def parse_atm_dict(atm_str):
    atm_dict = {}
    atm_str = atm_str.replace('\n', ' ')
    pattern = r"'(\w+)': tensor\((\[\[.*?\]\])"
    for match in re.finditer(pattern, atm_str):
        key = match.group(1)
        val = match.group(2)
        atm_dict[key] = parse_tensor_string(val)
    return atm_dict


def plot_convective_adjustment(atm_before, atm_after, precip_rate, amd_layer, fig, axs, options):
    ax1, ax2, ax3 = axs  # Unpack the three subplots

    # --- Temperature difference plot ---
    pressure_before = calc_pressure_atm_tensor(atm_before, options)
    pressure_after = calc_pressure_atm_tensor(atm_after, options)
    ax1.cla()
    temp_before = np.array(pressure_before).flatten()
    temp_after = np.array(pressure_after).flatten()
    pres = np.array(pressure_before).flatten()/1e5  # Pressure in bar
    temp_diff = temp_after - temp_before

    ax1.plot(temp_diff, pres, 'k-', label='After - Before')
    ax1.fill_betweenx(pres, 0, temp_diff, where=(temp_diff < 0), color='blue', alpha=0.3, label='Cooling')
    ax1.set_xlabel("Temperature Difference (K)")
    ax1.set_ylabel("Pressure (bar)")
    ax1.set_title("Temperature Change Due to Convective Adjustment")
    ax1.invert_yaxis()
    ax1.legend()
    ax1.grid(True)

    # --- AMD layer plot (only positive values) ---
    ax2.cla()
    amd_layer = np.array(amd_layer).flatten()
    #print("AMD Layer:", amd_layer)
    #amd_layer_pos = np.where(amd_layer > 0, amd_layer, np.nan)  # Mask non-positive values
    ax2.plot(amd_layer, pres, 'm-')
    ax2.set_xlim(0, 3)  # Set x-axis to start at 0
    ax2.set_xlabel("AMD precip [kg/m²]")
    ax2.set_ylabel("Pressure (bar)")
    ax2.set_title("AMD in each layer")
    ax2.invert_yaxis()
    ax2.grid(True)

     # --- Precipitation rate plot ---
    ax3.cla()
    ax3.plot(precip_rate, 'g-')
    ax3.set_xlabel("Timestep")
    ax3.set_ylabel("Precipitation Rate (m/s)")
    ax3.set_title("Precipitation Rate Over Time")
    ax3.grid(True)

    fig.tight_layout()
    fig.canvas.draw()
    plt.pause(0.001)

def calc_dyn_tempstep(btemp, dTdt_surf, atm_temps, dTdt_atm, dyn_timestep_safety_factor, Tmin, Tmax):
    inf_atm = torch.full_like(atm_temps, float("inf"))
    inf_surf = torch.full_like(dTdt_surf, float("inf"))

    # Only consider the thermal bound each cell is moving toward.
    dt_cool_atm = torch.where(dTdt_atm < 0, (Tmin - atm_temps) / dTdt_atm, inf_atm)
    dt_heat_atm = torch.where(dTdt_atm > 0, (Tmax - atm_temps) / dTdt_atm, inf_atm)
    dt_cool_surf = torch.where(dTdt_surf < 0, (Tmin - btemp) / dTdt_surf, inf_surf)
    dt_heat_surf = torch.where(dTdt_surf > 0, (Tmax - btemp) / dTdt_surf, inf_surf)

    dt_candidates = torch.cat([
        dt_cool_atm.reshape(-1),
        dt_heat_atm.reshape(-1),
        dt_cool_surf.reshape(-1),
        dt_heat_surf.reshape(-1),
    ])
    dt_candidates = dt_candidates[torch.isfinite(dt_candidates) & (dt_candidates > 0)]

    if dt_candidates.numel() == 0:
        return float("inf")

    # take whichever active bound is shorter
    dt_dyn = torch.min(dt_candidates).item()
    
    #still be conservative
    dt_dyn = dt_dyn / dyn_timestep_safety_factor

    #however, cant be too short
    if dt_dyn < 0.01:
        dt_dyn = 0.01
        print('Warning in calc_dyn_timestep: the model is getting very unstable and the timestep is very short. You should check what is going on.')

    return dt_dyn

def bulk_condensation_step_limits(atm, options, bulk_key, saturation, temperature_rate,
                                  candidate_dt, minimum_temperature, mass_error,
                                  previous_fallout=None, previous_dt=None):
    """Resolve frost onset and changes in the cooling-driven bulk fallout rate."""
    temp = atm["temp"]
    partial_pressure = atm[bulk_key] * atm["pres"]
    vapor_constant = Rgas_SI / saturation.mu
    vapor_mass = partial_pressure / (vapor_constant * temp) * atm["dz"]
    # Ignore the portion of the upper column whose entire vapor inventory
    # falls within the error budget.
    material = vapor_mass.flip(-1).cumsum(dim=-1).flip(-1) > mass_error
    saturation_pressure = saturation.sat_pressure(temp)
    active = partial_pressure >= 0.999 * saturation_pressure

    # The temperature operator keeps gas number density fixed. A crossing
    # therefore occurs when the saturation pressure divided by T falls to p/T.
    predicted_temp = (temp + temperature_rate.clamp_max(0) * candidate_dt).clamp_min(minimum_temperature)
    target = partial_pressure / temp
    crosses_frost = (
        material & ~active & (temperature_rate < 0)
        & (saturation.sat_pressure(predicted_temp) / predicted_temp <= target)
    )
    frost_dt = math.inf
    if crosses_frost.any():
        lower = predicted_temp[crosses_frost]
        upper = temp[crosses_frost]
        crossing_target = target[crosses_frost]
        for _ in range(18):
            midpoint = (lower + upper) / 2
            below_frost = saturation.sat_pressure(midpoint) / midpoint <= crossing_target
            lower = torch.where(below_frost, midpoint, lower)
            upper = torch.where(below_frost, upper, midpoint)
        # Finish the approach on the dry side. Landing on the cold bracket
        # would run the moist adjustment during the step that reaches onset.
        frost_dt = float(((upper - temp[crosses_frost]) / temperature_rate[crosses_frost]).min())

    # At saturation, cooling is shared between sensible cooling and latent heat.
    density = (atm["pres"] * options.mean_mol_weight / (Rgas_SI * temp)).clamp_min(options.rho_rt_cutoff)
    capacity = density * options.cp[0:1, :] * atm["dz"]
    latent_heat = saturation.latent_heat(temp)
    saturated_mass = saturation_pressure / (vapor_constant * temp) * atm["dz"]
    mass_slope = (saturated_mass / temp * (latent_heat / (vapor_constant * temp) - 1)).clamp_min(0)
    cooling = (-capacity * temperature_rate).clamp_min(0)
    fallout = torch.where(
        material & active, cooling * mass_slope / (capacity + latent_heat * mass_slope), 0.0,
    )
    fallout_dt = math.inf
    if previous_fallout is not None:
        rate_change = float((fallout - previous_fallout).abs().sum(dim=-1).max())
        if rate_change > 0:
            fallout_dt = math.sqrt(2 * mass_error * previous_dt / rate_change)
    return frost_dt, fallout_dt, fallout


def fmt(x):
    if isinstance(x, (int, np.integer)):
        return f"{x:12d}"
    try:
        return f"{float(x):12.6e}"
    except:
        return f"{str(x):>12}"


#atm, grav, and mean_mol_weight are in SI
#note this function is in cgs units until the very end, when it converts to SI
def calc_surface_fluxes(atm, photo_intermediate_filename, grav, mean_mol_weight, aerosols_list, aero_condensed_densities, dry_vdeps):
    
    surface_fluxes = {}
    pchem_file_data = load_atmosphere_file(photo_intermediate_filename)

    temp_surf = atm['temp'][0, 0].item()
    pres_surf = atm['pres'][0, 0].item()
    air_number_dens_surf = pres_surf/(kb_SI * temp_surf) * 1e-6 #convert to cgs
    air_rho_surf = (pres_surf * mean_mol_weight[0, 0].item())/(Rgas_SI * temp_surf) * 0.001 #convert to cgs
    viscosity_surf = dynamic_viscosity_air(temp_surf) #is in cgs
    grav_cgs = grav*100 #convert to cgs

    for species in aerosols_list:
        aero_condensed_density = aero_condensed_densities[species] # is in cgs
        radius_surf = pchem_file_data[species + '_r'][0] #is in cgs
        fall_velocity_surf =  fall_velocity(grav_cgs, radius_surf, aero_condensed_density, air_rho_surf, viscosity_surf) #is in cgs
        slip_correction_factor_surf = slip_correction_factor(radius_surf, air_number_dens_surf) #is in cgs
        aero_vdep = fall_velocity_surf * slip_correction_factor_surf #is in cgs
        gas_phase_name = species[:-3]
        gas_phase_mr_surf = pchem_file_data[gas_phase_name][0]
        flux = (aero_vdep * atm['x' + species][0, 0].item() + dry_vdeps[gas_phase_name] * gas_phase_mr_surf) * air_number_dens_surf * 1e4 # convert to SI at the end
        surface_fluxes[species] = flux
    
    return surface_fluxes

def get_aero_densities(aerosols_list, rxn_yaml_filename):
    aero_densities = {}

    for species in aerosols_list:
        aero_condensed_density = load_particle_info(species, rxn_yaml_filename).density * 0.001 #convert to cgs
        aero_densities[species] = aero_condensed_density

    return aero_densities

def get_aero_species_dry_vdeps(aerosols_list, pchem_settings_filename):
    dry_vdeps = {}

    with open(pchem_settings_filename, "r") as file:
        data = yaml.safe_load(file)
    boundary_conditions = data.get("boundary-conditions", [])
    bc_dict = {item['name']: item for item in boundary_conditions}

    for species in aerosols_list:
        dry_vdep = bc_dict[species[:-3]]['lower-boundary']['vdep']
        dry_vdeps[species[:-3]] = dry_vdep

    return dry_vdeps

def dynamic_viscosity_air(T):
    """
    Dynamic viscosity of air [dyn s / cm^2]
    Using Sutherland’s formula, White (2006).
    """
    T0 = 273.0       # K
    eta0 = 1.716e-5  # N s / m^2
    S = 111.0        # K
    unit_conversion = 10.0  # [dyn s/cm^2] per [N s/m^2]

    eta = (unit_conversion * eta0 *
           (T / T0) ** 1.5 *
           (T0 + S) / (T + S))
    return eta

def slip_correction_factor(particle_radius, number_density):
    """
    Cunningham slip correction factor.
    
    Parameters
    ----------
    particle_radius : cm
    number_density         : molecules / cm^3
    """
    area_of_molecule = 6.0e-15  # cm^2
    # mean free path lambda
    lam = 1.0 / (number_density * area_of_molecule)

    correct_fac = 1.0 + (lam / particle_radius) * (
        1.257 + 0.4 * np.exp(-1.1 * particle_radius / lam)
    )
    return correct_fac

def fall_velocity(grav, particle_radius, particle_density, air_density, viscosity):
    """
    Gravitational settling velocity (Stokes law).
    
    Parameters
    ----------
    grav             : gravity [cm/s^2]
    particle_radius  : radius [cm]
    particle_density : g/cm^3
    air_density      : g/cm^3
    viscosity        : dyn s / cm^2
    """
    return ((2.0 / 9.0) * grav * particle_radius**2 *
            (particle_density - air_density) / viscosity)

def init_main_nc(filename, atm, bc, all_harp_condensate_keys, aerosols_list):
    """Initialize the compact averaged-output NetCDF schema."""
    alt = np.array(atm['alt']).flatten()
    data = {
        'time': [0.0],
        'alt': alt,
        'surface_temp': ('time', [float(bc['btemp'])]),
        'tot_time': ('time', [0.0]),
        'dt': ('time', [0.0]),
        'cond_net': ('time', [0.0]),
    }

    for key in all_harp_condensate_keys:
        species = key[1:]
        data[f'precip_rate_{species}'] = ('time', [0.0])
        data[f'surf_ice_{species}'] = ('time', [0.0])

    for aerosol in aerosols_list:
        data[aerosol[:-3] + '_sflx'] = ('time', [0.0])

    for key, values in atm.items():
        if key != 'alt':
            data[key] = (('time', 'alt'), [np.array(values).flatten()])

    empty_profile = np.zeros_like(alt)
    for key in all_harp_condensate_keys:
        data[f'rh_{key[1:]}'] = (('time', 'alt'), [empty_profile])

    ds = xr.Dataset(data)
    ds.encoding['unlimited_dims'] = ['time']
    for variable in ds.variables:
        ds[variable].encoding.pop('chunksizes', None)

    ds.to_netcdf(
        filename,
        mode='w',
        format='NETCDF4',
        engine='netcdf4',
        unlimited_dims=['time'],
    )

def write_step_nc(
    filename,
    tot_time,
    atm,
    bc,
    precip_rates,
    cond_net,
    surf_fluxes,
    all_harp_condensate_keys,
    dt_dyn,
    rh_condensates,
    surface_ice_reservoirs,
):
    alt = np.array(atm['alt']).flatten()
    data = {
        'time': [tot_time],
        'alt': alt,
        'dt': ('time', [dt_dyn]),
        'surface_temp': ('time', [float(bc['btemp'])]),
        'tot_time': ('time', [float(tot_time)]),
        'cond_net': ('time', [float(cond_net)]),
    }

    for rate, key in zip(precip_rates, all_harp_condensate_keys):
        species = key[1:]
        data[f'precip_rate_{species}'] = ('time', [float(rate)])
        data[f'surf_ice_{species}'] = (
            'time',
            [float(surface_ice_reservoirs[key])],
        )

    for key, relative_humidity in zip(
        all_harp_condensate_keys, rh_condensates
    ):
        data[f'rh_{key[1:]}'] = (
            ('time', 'alt'),
            [np.array(relative_humidity).flatten()],
        )

    for key, values in atm.items():
        if key != 'alt':
            data[key] = (('time', 'alt'), [np.array(values).flatten()])

    for key, value in surf_fluxes.items():
        data[key[:-3] + '_sflx'] = ('time', [value])

    temporary_filename = filename + ".tmp"
    try:
        xr.Dataset(data).to_netcdf(
            temporary_filename,
            mode='w',
            format='NETCDF4',
        )
        os.replace(temporary_filename, filename)
    finally:
        if os.path.exists(temporary_filename):
            os.remove(temporary_filename)

def extract_num(path):
    base = os.path.basename(path)
    number_str = base.rsplit("_", 1)[-1].replace(".nc", "")
    return int(number_str)

def clear_step_outputs(outdir):
    """Remove temporary individual outputs after selecting a restart state."""
    for f in glob.glob(os.path.join(outdir, "*.nc")):
        if STEP_FILE_RE.search(os.path.basename(f)):
            try:
                os.remove(f)
            except OSError as e:
                print(f"Could not delete old step output {f}: {e}")


def merge_ncs(main_nc, outdir, end_step, merge_step=1):
    """Average and append the complete output block ending at ``end_step``."""
    if merge_step <= 0:
        raise ValueError("merge_step must be positive")

    files_by_step = {}
    for filename in glob.glob(os.path.join(outdir, "*.nc")):
        match = STEP_FILE_RE.search(os.path.basename(filename))
        if match:
            files_by_step[int(match.group(1))] = filename

    first_step = end_step - merge_step + 1
    expected_steps = range(first_step, end_step + 1)
    missing_steps = [step for step in expected_steps if step not in files_by_step]
    if missing_steps:
        print(
            "Warning: output block is incomplete; refusing to append it. "
            f"Missing steps: {missing_steps}"
        )
        return

    files = [files_by_step[step] for step in expected_steps]
    ds_list, valid_files = [], []
    try:
        for filename in files:
            ds_list.append(xr.open_dataset(filename).load())
            valid_files.append(filename)
    except OSError as e:
        print(f"Warning: output block is unreadable; refusing to append it: {e}")
        for ds in ds_list:
            ds.close()
        return

    combined = None
    averaged_frame = None

    try:
        combined = xr.concat(ds_list, dim="time", join='outer', data_vars='all')
        weights = combined['dt']
        data_to_avg = combined.drop_vars(['dt'])
        averaged_flat = data_to_avg.weighted(weights).mean(dim="time")
        averaged_flat['dt'] = weights.mean(dim="time")
        avg_time_val = (combined.time * weights).sum() / weights.sum()
        averaged_frame = averaged_flat.expand_dims(time=[avg_time_val])

        if os.path.exists(main_nc):
            with nc.Dataset(main_nc, 'a') as dst:
                time_dim = dst.dimensions['time']
                if not time_dim.isunlimited():
                    raise RuntimeError("time must be unlimited")

                start_idx = len(time_dim)

                for var_name, var_data in averaged_frame.variables.items():
                    if var_name in dst.variables and 'time' in dst.variables[var_name].dimensions:
                        dst_var = dst.variables[var_name]
                        expected_dims = dst_var.dimensions

                        expanded_data = var_data
                        for dim in expected_dims:
                            if dim not in expanded_data.dims:
                                expanded_data = expanded_data.expand_dims(dim)

                        data_to_write = expanded_data.transpose(*expected_dims).values
                        axis_idx = expected_dims.index('time')
                        slices = [slice(None)] * len(expected_dims)
                        slices[axis_idx] = start_idx
                        data_to_write_squeezed = np.squeeze(data_to_write, axis=axis_idx)
                        dst_var[tuple(slices)] = data_to_write_squeezed

                dst.sync()
        else:
            averaged_frame.encoding['unlimited_dims'] = ['time']
            for var in averaged_frame.variables:
                averaged_frame[var].encoding.pop('chunksizes', None)
            averaged_frame.to_netcdf(
                main_nc,
                mode='w',
                format='NETCDF4',
                engine='netcdf4',
                unlimited_dims=['time']
            )

    finally:
        for ds in ds_list:
            ds.close()
        if combined is not None:
            combined.close()
        if averaged_frame is not None:
            averaged_frame.close()

    for filename in valid_files:
        try:
            os.remove(filename)
        except OSError as e:
            print(f"Could not delete {filename}: {e}")

#we assume that only the radiatively active gasses participate in the calculation of the heat capacity
#this should be a good assumption, since most of the bulk gasses in the atmosphere should play some part in the radiation
#even nitrogen should participate in a CIA, so should show up in the atm

def calc_cp_list(photo_keys, photochem_rxn_file, species_mol_weights, bulk_condensate_key):
    with open(photochem_rxn_file, "r") as f:
        data = yaml.safe_load(f)

    species_data_list = {s["name"]: s for s in data.get("species", [])}

    cp_model_list = []

    for i, species in enumerate(photo_keys):
        if species.endswith("aer"):
            species = species[:-3]
        species_entry = species_data_list.get(species)
        if not species_entry or "thermo" not in species_entry:
            raise ValueError(f"No thermo data found for species '{species}'")

        thermo = species_entry["thermo"]

        temperature_ranges = thermo["temperature-ranges"]
        shomate_data = thermo["data"]

        cp_model = ShomateCp(species_mol_weights[i], temperature_ranges, shomate_data)

        cp_model_list.append(cp_model)
    
    if bulk_condensate_key != '':
        bulk_condensate_properties = load_particle_info(bulk_condensate_key + "aer", photochem_rxn_file)
        cp_model_list.append(bulk_condensate_properties)

    return cp_model_list



def calc_alpha(temp, mu_bar, grav, kzz, rh, rhc, pchem_k_cond, pchem_smooth_factor, dt_dyn):
    # Ensure rh and rhc are tensors with the same type and device as 'temp'
    rh = torch.as_tensor(rh, dtype=temp.dtype, device=temp.device)
    rhc = torch.as_tensor(rhc, dtype=temp.dtype, device=temp.device)

    # 1. Base variables
    scale_height = (Rgas_SI * temp) / (mu_bar * grav)
    cond_rate0 = pchem_k_cond * (kzz / (scale_height ** 2.0))

    # rhc is defined by your parameter dictionary

    # 2. Calculate the exact continuous rate, k
    rh_fraction = (rh - rhc) / (pchem_smooth_factor * rhc)
    k = cond_rate0 * (2.0 / np.pi) * torch.atan(rh_fraction)

    # 3. Calculate alpha safely
    # Define a tiny threshold to catch the 0/0 limit
    threshold = 1e-5
    is_near_rhc = torch.abs(rh - rhc) < threshold

    # 3a. Exact formula for standard supersaturation
    alpha_exact = (k * rh * dt_dyn) / (rh - rhc)

    # 3b. The exact analytical limit as RH -> rhc
    alpha_limit = cond_rate0 * (2.0 / np.pi) * (dt_dyn / pchem_smooth_factor)

    # 3c. Combine them
    alpha = torch.where(is_near_rhc, alpha_limit, alpha_exact)

    # 4. Enforce physical bounds (cannot condense more than 100% of excess vapor)
    alpha = torch.clamp(alpha, min=0.0, max=1.0)

    return alpha

def calc_cp(cp_model_list, atm, species_mol_weights, harp_keys, bulk_condensate_key, main_condensate_key):
    bulk_condensate_harp_key = "x" + bulk_condensate_key

    # Track the pure dry/vapor isobaric specific heat separately first.
    cp_dry = torch.zeros_like(atm["temp"])
    mu_bar = torch.zeros_like(atm["temp"])

    # 1. Calculate base specific heat and mean molecular weight
    for i, key in enumerate(harp_keys):
        cp_val = cp_model_list[i].cp(atm["temp"])          # calc cp(T)
        cp_dry += atm[key] * cp_val * species_mol_weights[i]

        mu_bar += atm[key] * species_mol_weights[i]

    # Clone the dry cp to start building the effective saturated cp.
    cp_eff = cp_dry.clone()

    # Add latent heat terms only to the effective cp.
    for i, key in enumerate(harp_keys):
        if key == bulk_condensate_harp_key == main_condensate_key:
            svp = cp_model_list[-1].saturation_data.sat_pressure(atm["temp"])
            rh = ((atm[bulk_condensate_harp_key] * atm["pres"])/svp)[0]

            Rv = Rgas_SI/species_mol_weights[i]
            #if torch.any(rh >= 1.0):
            l = cp_model_list[-1].saturation_data.latent_heat(atm["temp"])
            latent_cp_term = (atm[bulk_condensate_harp_key] * l * species_mol_weights[i])/atm["temp"] * ((l/(Rv * atm["temp"])) - 1)
            cp_eff += latent_cp_term

    cp = torch.cat([cp_dry, cp_eff], dim=0)

    # 5. Divide by mean molecular weight (PyTorch broadcasting handles [2, nlyr] / [1, nlyr])
    cp = cp / mu_bar

    return cp, mu_bar

def calc_Tfrost(P_target, sat_data, Rgas_SI, T_guess=None, iterations=5):
    """
    Vectorized Newton-Raphson solver to find the exact frost point temperature.
    Works with both scalars and PyTorch tensors.
    """
    # Default guess: Triple point is a very safe starting point for sublimation
    if T_guess is None:
        if isinstance(P_target, torch.Tensor):
            T_iter = torch.full_like(P_target, sat_data.T_triple, dtype=torch.float64)
        else:
            T_iter = sat_data.T_triple
    else:
        # Clone the guess to avoid modifying the original variable (like bc["btemp"])
        T_iter = T_guess.clone() if isinstance(T_guess, torch.Tensor) else T_guess
        
    # Get the specific gas constant for this species
    Rv = Rgas_SI / sat_data.mu
    
    for _ in range(iterations):
        # 1. Evaluate P_sat and Latent Heat at the current guessed temperature
        P_sat = sat_data.sat_pressure(T_iter)
        L = sat_data.latent_heat(T_iter)
        
        # 2. Calculate the error
        error = P_sat - P_target
        
        # 3. Calculate derivative (Clausius-Clapeyron): dP/dT = (L * P_sat) / (Rv * T^2)
        derivative = (L * P_sat) / (Rv * T_iter**2)
        
        # Prevent division by zero just in case
        if isinstance(derivative, torch.Tensor):
            derivative = torch.clamp(derivative, min=1e-10)
        else:
            derivative = max(derivative, 1e-10)
            
        # 4. Update guess
        T_iter = T_iter - (error / derivative)
        
    return T_iter

def check_and_rebin_startfile(photo_intermediate_filename, photo_settings_yaml_filename):
    pchem_file_data = load_atmosphere_file(photo_intermediate_filename)
    old_nlyr_photo = len(pchem_file_data['press'])

    with open(photo_settings_yaml_filename, 'r') as f:
        settings = yaml.safe_load(f)
    grid = settings['atmosphere-grid']
    z_bot = float(grid['bottom'])/1e5   #convert to km
    z_top = float(grid['top'])/1e5      #convert to km
    nlyr_new = int(grid['number-of-layers'])

    if old_nlyr_photo != nlyr_new:
        print(f"Rebinning photochem start file from {old_nlyr_photo} to {nlyr_new} layers.")
        pchem_file_data_rebinned = rebin_atmosphere_data(pchem_file_data, nlyr_new, z_bot, z_top)
        modify_atmospheric_parameters(pchem_file_data_rebinned , {}, output_filepath=photo_intermediate_filename)

# Rebin the atmosphere data, and make everything constant above and below any alt that was not previously defined
def rebin_atmosphere_data(pchem_file_data, nlyr_new, z_bot, z_top):
    old_alt = np.array(pchem_file_data['alt'])
    old_zbot = old_alt[0]
    old_ztop = old_alt[-1]

    # make the new alt grid
    z_levels = np.linspace(z_bot, z_top, nlyr_new + 1)
    z_centers = 0.5 * (z_levels[:-1] + z_levels[1:])
    new_alt = z_centers

    rebinned_data = {}
    for key, values in pchem_file_data.items():
        if key == 'alt':
            rebinned_data[key] = new_alt
            continue
        else:
            old_values = np.array(values)
            interp_values = np.interp(new_alt, old_alt, old_values, left=old_values[0], right=old_values[-1])
            rebinned_data[key] = interp_values

    return rebinned_data

def get_restart_state(params):
    """Restart from whichever output file was modified most recently."""
    main_nc = params["out_filename"]
    outdir = params["outdir_name"]
    merge_step = int(params.get("merge_step", 1))

    def read_final_record(dataset, filename):
        if dataset.sizes.get("time", 0) == 0:
            raise RuntimeError(f"Restart file {filename} has no time records")
        surface_ice = {
            "x" + name.removeprefix("surf_ice_"): float(
                dataset[name].isel(time=-1).values
            )
            for name in dataset.variables
            if name.startswith("surf_ice_")
        }
        return (
            float(dataset["tot_time"].isel(time=-1).values),
            float(dataset["surface_temp"].isel(time=-1).values),
            surface_ice,
        )

    candidates = []
    for filename in glob.glob(os.path.join(outdir, "*.nc")):
        match = STEP_FILE_RE.search(os.path.basename(filename))
        if match is None:
            continue
        try:
            with xr.open_dataset(filename) as ds:
                if ds.sizes.get("time", 0) == 0:
                    continue
                missing_fields = missing_restart_fields(
                    ds.variables,
                    params["harp_species_dict"],
                )
                if missing_fields:
                    print(
                        f"Warning: ignoring incomplete restart step file "
                        f"{filename}; missing {missing_fields}"
                    )
                    continue
            candidates.append(
                (os.path.getmtime(filename), int(match.group(1)), filename)
            )
        except Exception as e:
            print(f"Warning: could not read restart step file {filename}: {e}")

    main_modified_time = (
        os.path.getmtime(main_nc) if os.path.exists(main_nc) else None
    )
    step_candidate = select_newer_step_candidate(
        candidates,
        main_modified_time,
    )

    if step_candidate is not None:
        _, step, restart_filename = step_candidate
        source_description = "newer individual step"
        with xr.open_dataset(restart_filename) as ds:
            tot_time, surface_temp, surface_ice = read_final_record(
                ds, restart_filename
            )
    elif os.path.exists(main_nc):
        restart_filename = main_nc
        with xr.open_dataset(restart_filename) as ds:
            if ds.sizes.get("time", 0) == 0:
                raise RuntimeError(
                    f"Restart file {restart_filename} has no time records"
                )
            first_tot_time = float(ds["tot_time"].isel(time=0).values)
            first_dt = (
                float(ds["dt"].isel(time=0).values)
                if "dt" in ds.variables
                else float("nan")
            )
            step = infer_averaged_restart_step(
                ds.sizes["time"], merge_step, first_tot_time, first_dt
            )
            tot_time, surface_temp, surface_ice = read_final_record(
                ds, restart_filename
            )
        source_description = "final averaged record"
    else:
        raise FileNotFoundError(
            f"No averaged output {main_nc} and no valid step files in {outdir}"
        )

    print(
        f"Restarting from {source_description} in {restart_filename}: "
        f"step={step}, tot_time={tot_time}"
    )
    return step, tot_time, surface_temp, surface_ice, restart_filename


def restore_output_checkpoint_to_photochem(
    checkpoint_nc,
    photo_intermediate_filename,
    pchem_species,
    harp_species,
):
    """Copy the selected output record into the photochemical restart."""
    photo_data = load_atmosphere_file(photo_intermediate_filename)
    if photo_data is None:
        raise RuntimeError(
            f"Could not read photochemical restart file "
            f"{photo_intermediate_filename}"
        )

    with xr.open_dataset(checkpoint_nc) as ds:
        output_alt_km = np.asarray(ds["alt"].values).squeeze() / 1.0e3
        target_alt_km = np.asarray(photo_data["alt"]).squeeze()

        def checkpoint_profile(name):
            if name not in ds.variables:
                raise KeyError(
                    f"Restart file {checkpoint_nc} is missing {name}"
                )
            values = np.asarray(
                ds[name].isel(time=-1).values
            ).squeeze()
            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Restart profile {name} contains non-finite values"
                )
            return np.interp(target_alt_km, output_alt_km, values)

        updates = {
            "temp": checkpoint_profile("temp"),
            **{
                photo_key: checkpoint_profile(harp_key)
                for photo_key, harp_key in zip(pchem_species, harp_species)
            },
        }

        if "pres" in ds.variables:
            pressure_pa = checkpoint_profile("pres")
            updates["press"] = pressure_pa / 1.0e5
            if "den" in photo_data:
                updates["den"] = (
                    pressure_pa / (kb_SI * updates["temp"]) / 1.0e6
                )

    modify_atmospheric_parameters(
        photo_data,
        updates,
        output_filepath=photo_intermediate_filename,
    )


def calc_energy_balance(
    netflux,
    dTdt_latent,
    atm,
    options,
    surface_heat_capacity,
    surface_ice_change,
    all_harp_condensate_keys,
    all_condensate_properties_list,
    dt,
    surface_temp,
    energy_from_evap_press_species,
    latent,
    surface,
    surf_forcing,
    surface_temp_before_step,
    radiative,
    photochem_vapor_phase_energy_change,
    print_ledger=False,
):
    """Diagnose the column energy ledger in W m^-2."""
    def rate(energy):
        return energy / dt

    net_flux_toa = -netflux[..., -1]
    atm_radiative_input = netflux[..., 0] - netflux[..., -1]
    atm_radiative_planned = rate(radiative["planned_sensible_energy"])
    atm_radiative_storage = rate(radiative["applied_sensible_energy"])
    atmospheric_clamp = rate(radiative["clamp_energy"])
    radiative_error = atm_radiative_planned - atm_radiative_input

    latent_sensible_gain = rate(latent["sensible_gain"])
    convective_mixing = rate(latent["convective_mixing_energy_change"])
    convective_clamp = rate(latent["convective_clamp_energy"])
    atmospheric_storage = (
        atm_radiative_storage
        + latent_sensible_gain
        + convective_mixing
        + convective_clamp
    )

    surface_sensible_storage = (
        surface_heat_capacity
        * (surface_temp - surface_temp_before_step)
        / dt
    )
    surface_clamp = rate(surface["clamp_energy"])
    photochem_surface_exchange = rate(energy_from_evap_press_species)
    photochem_vapor_storage = rate(photochem_vapor_phase_energy_change)

    surface_latent_heats = [
        prop.saturation_data.latent_heat(surface_temp)
        for prop in all_condensate_properties_list
    ]
    final_latent_heat_approximation = surface_phase_storage_rate(
        [surface_ice_change[key] for key in all_harp_condensate_keys],
        surface_latent_heats,
        dt,
    )
    surface_phase_storage = rate(surface["phase_energy_change"])
    surface_phase_event_mismatch = (
        final_latent_heat_approximation - surface_phase_storage
    )

    condensation_phase_energy_loss = -rate(latent["phase_release"])
    condensation_pair_error = rate(
        condensation_pair_residual(
            latent["sensible_gain"],
            latent["phase_release"],
        )
    )
    surface_evap_cooling = -rate(surface["evaporation_energy"])
    cp_atm = options.cp[0:1, :]
    rho = (atm["pres"] * options.mean_mol_weight) / (atm["temp"] * Rgas_SI)
    latent_tendency_estimate = torch.sum(
        cp_atm * rho * dTdt_latent * atm["dz"],
        dim=-1,
    )

    release_by_species = latent["phase_release_by_species"]
    external_reservoir_keys = surface["external_reservoir_species"]
    external_reservoir_phase_storage = (
        external_reservoir_phase_storage_rate(
            sum(
                release_by_species[key]
                for key in external_reservoir_keys
            ),
            dt,
        )
    )
    total_phase_storage = (
        surface_phase_storage
        + photochem_vapor_storage
        + external_reservoir_phase_storage
    )
    handled_condensation_release = rate(sum(
        release_by_species[key]
        for key in all_harp_condensate_keys
        if key not in external_reservoir_keys
    ))
    precipitation_phase_storage = rate(
        surface["precipitation_phase_energy_change"]
    )
    precipitation_temperature_gap = (
        handled_condensation_release
        + precipitation_phase_storage
    )
    known_latent_closure_terms = (
        condensation_pair_error
        + precipitation_temperature_gap
    )

    # Clamps are artificial external exchanges, so include them as forcing.
    clamp_exchange = atmospheric_clamp + convective_clamp + surface_clamp
    energy_residual = column_energy_residual(
        net_flux_toa + clamp_exchange,
        atmospheric_storage,
        surface_sensible_storage,
        total_phase_storage,
    )
    unexplained_residual = (
        energy_residual
        + radiative_error
        + convective_mixing
        + known_latent_closure_terms
    )

    ledger = {
        "net_flux_toa": net_flux_toa,
        "surface_radiative_input": surf_forcing,
        "atm_radiative_flux_input": atm_radiative_input,
        "atm_radiative_planned_storage": atm_radiative_planned,
        "atm_radiative_storage": atm_radiative_storage,
        "radiative_operator_error": radiative_error,
        "atmospheric_clamp_exchange": atmospheric_clamp,
        "convective_mixing_energy_change": convective_mixing,
        "convective_clamp_exchange": convective_clamp,
        "convective_max_iterations_reached": latent[
            "max_iterations_reached"
        ],
        "atm_latent_sensible_gain": latent_sensible_gain,
        "atm_latent_tendency_estimate": latent_tendency_estimate,
        "condensation_phase_energy_loss": condensation_phase_energy_loss,
        "condensation_pair_error": condensation_pair_error,
    }
    for key in all_harp_condensate_keys:
        ledger[f"condensation_release_{key[1:]}"] = rate(
            release_by_species[key]
        )
    ledger.update({
        "surface_sensible_storage": surface_sensible_storage,
        "surface_evap_cooling": surface_evap_cooling,
        "photochem_surface_exchange": photochem_surface_exchange,
        "photochem_vapor_phase_storage": photochem_vapor_storage,
        "surface_clamp_exchange": surface_clamp,
        "surface_phase_storage": surface_phase_storage,
        "external_reservoir_phase_storage": (
            external_reservoir_phase_storage
        ),
        "total_phase_storage": total_phase_storage,
        "surface_phase_final_L_approximation": final_latent_heat_approximation,
        "surface_phase_event_mismatch": surface_phase_event_mismatch,
        "precipitation_phase_storage_at_surface": precipitation_phase_storage,
        "precipitation_temperature_enthalpy_gap": precipitation_temperature_gap,
        "known_latent_closure_terms": known_latent_closure_terms,
        "unexplained_residual": unexplained_residual,
        "E_net": energy_residual,
    })

    if print_ledger:
        for name, value in ledger.items():
            print(name, value)

    diagnostics = {
        ("energy_residual" if name == "E_net" else f"energy_{name}"): value
        for name, value in ledger.items()
    }
    return energy_residual, diagnostics

def get_condensate_bc_types(file_path, condensate_keys):
    """
    Reads the settings YAML and returns a list of boundary condition types 
    ('press' or 'flux') corresponding to the provided condensate keys.
    """
    yaml = YAML()
    
    # Load YAML
    with open(file_path, "r") as file:
        yaml_data = yaml.load(file)

    boundary_conditions = yaml_data.get("boundary-conditions", [])
    bc_types = []

    for key in condensate_keys:
        # Remove the leading 'x' if it exists
        species_name = key[1:] if key.startswith("x") else key
        species_found = False

        for entry in boundary_conditions:
            if entry.get("name") == species_name:
                species_found = True
                
                # Some species (like O1D in your example) might not have a lower-boundary
                lower_boundary = entry.get("lower-boundary", {})
                bc_type_raw = lower_boundary.get("type", "").lower()

                # Determine if it's a flux or press BC
                if "flux" in bc_type_raw:
                    bc_types.append("flux")
                elif "press" in bc_type_raw:
                    bc_types.append("press")
                else:
                    raise ValueError(
                        f"ERROR: Species '{species_name}' has an unrecognized or missing "
                        f"lower-boundary type: '{bc_type_raw}'"
                    )
                break # Move to the next key once found

        # Sanity check if the species wasn't in the YAML
        if not species_found:
            raise KeyError(f"ERROR: Species '{species_name}' was not found in {file_path}")

    return bc_types

def calc_surface_balance_pre_pchem(
    surf_forcing, atm, bc, cSurf, dt,
    all_harp_condensate_keys, all_condensate_properties_list,
    total_precip_rates, bulk_condensate_key,
    bc_types, surface_ice_reservoirs, options,
    Tmin, Tmax,
    harp_species_dict,
    pressure_dilution_factor=None
):
    total_forcing = (
        surf_forcing.clone()
        if isinstance(surf_forcing, torch.Tensor)
        else surf_forcing
    )
    energy = {
        "evaporation_energy": 0.0,
        "phase_energy_change": 0.0,
        "precipitation_phase_energy_change": 0.0,
        "external_reservoir_species": set(),
        "clamp_energy": 0.0,
    }

    if bulk_condensate_key != '':
        bulk_condensate_key = 'x' + bulk_condensate_key

    surface_temp = bc["btemp"]
    delta_pressure_bulk = 0.0

    if pressure_dilution_factor is None:
        pressure_dilution_factor = torch.ones_like(atm["pres"])

    def apply_bottom_layer_pressure_change(pressure_change):
        old_pressure = atm["pres"][0, 0].clone()
        new_pressure = torch.clamp(old_pressure + pressure_change, min=1e-20)
        dilution = old_pressure / new_pressure

        atm["pres"][0, 0] = new_pressure
        pressure_dilution_factor[0, 0] = pressure_dilution_factor[0, 0] * dilution

        for key in harp_species_dict:
            atm[key][0, 0] = atm[key][0, 0] * dilution

    # Re-evaporate precipitation where the surface energy and vapor deficit allow.
    for i, key in enumerate(all_harp_condensate_keys):
        is_bulk = (key == bulk_condensate_key)
        if not is_bulk and bc_types[i] != 'flux':
            energy["external_reservoir_species"].add(key)
            continue

        prop = all_condensate_properties_list[i]
        latent_heat = prop.saturation_data.latent_heat(surface_temp)
        partial_pressure = atm[key][0, 0] * atm['pres'][0, 0]
        frost_temp = calc_Tfrost(
            partial_pressure, prop.saturation_data, Rgas_SI
        )
        precip_mass = total_precip_rates[i] * prop.density * dt
        ice_before = surface_ice_reservoirs[key]
        energy["precipitation_phase_energy_change"] = (
            energy["precipitation_phase_energy_change"]
            - latent_heat * precip_mass
        )

        if surface_temp > frost_temp:
            if isinstance(surface_temp, torch.Tensor):
                temperature_margin = torch.clamp(
                    surface_temp - frost_temp, min=0.0
                )
                available_energy = torch.clamp(
                    temperature_margin * cSurf + total_forcing * dt,
                    min=0.0,
                )
            else:
                temperature_margin = max(0.0, surface_temp - frost_temp)
                available_energy = max(
                    0.0, temperature_margin * cSurf + total_forcing * dt
                )

            energy_limited_mass = available_energy / latent_heat

            saturation_pressure = prop.saturation_data.sat_pressure(surface_temp)
            pressure_deficit = saturation_pressure - partial_pressure
            if isinstance(saturation_pressure, torch.Tensor):
                pressure_deficit = torch.clamp(pressure_deficit, min=0.0)
            else:
                pressure_deficit = max(0.0, pressure_deficit)

            bottom_temperature = atm["temp"][0, 0]
            vapor_deficit_mass = layer_mass_for_local_pressure_change(
                pressure_deficit,
                bottom_temperature,
                prop.saturation_data.mu,
                atm["dz"][0],
            )

            available_mass = (
                precip_mass
                if is_bulk
                else precip_mass + surface_ice_reservoirs[key]
            )

            if isinstance(energy_limited_mass, torch.Tensor):
                evaporated_mass = torch.clamp(
                    torch.minimum(energy_limited_mass, vapor_deficit_mass),
                    max=available_mass,
                )
                evaporation_occurred = torch.any(evaporated_mass > 0).item()
            else:
                evaporated_mass = min(
                    energy_limited_mass, vapor_deficit_mass, available_mass
                )
                evaporation_occurred = evaporated_mass > 0

            if is_bulk:
                surface_ice_reservoirs[key] = (
                    surface_ice_reservoirs[key]
                    + precip_mass
                    - evaporated_mass
                )
            else:
                surface_ice_reservoirs[key] = available_mass - evaporated_mass

            evaporation_energy = evaporated_mass * latent_heat
            total_forcing = total_forcing - evaporation_energy / dt
            energy["evaporation_energy"] = (
                energy["evaporation_energy"] + evaporation_energy
            )

            if evaporation_occurred:
                local_pressure_change = (
                    local_pressure_change_for_layer_mass(
                        evaporated_mass,
                        bottom_temperature,
                        prop.saturation_data.mu,
                        atm["dz"][0],
                    )
                ).squeeze()
                old_pressure = atm['pres'][0, 0].clone()
                old_mixing_ratio = atm[key][0, 0].clone()
                apply_bottom_layer_pressure_change(local_pressure_change)
                atm[key][0, 0] = (
                    old_mixing_ratio * old_pressure + local_pressure_change
                ) / atm["pres"][0, 0]

                if is_bulk:
                    delta_pressure_bulk = (
                        delta_pressure_bulk
                        + column_pressure_change_for_mass(
                            evaporated_mass,
                            options.grav,
                        )
                    )
        else:
            surface_ice_reservoirs[key] = (
                surface_ice_reservoirs[key] + precip_mass
            )

        energy["phase_energy_change"] = (
            energy["phase_energy_change"]
            - latent_heat * (surface_ice_reservoirs[key] - ice_before)
        )

    # Exchange bulk surface ice while pinning the surface to its frost point.
    if bulk_condensate_key == '':
        dTdt_surf = total_forcing / cSurf
    else:
        bulk_index = all_harp_condensate_keys.index(bulk_condensate_key)
        bulk_prop = all_condensate_properties_list[bulk_index]
        num_substeps = 10
        accumulated_local_pressure_change = 0.0
        accumulated_boundary_pressure_change = 0.0
        energy_per_substep = total_forcing * dt / num_substeps
        if torch.is_tensor(energy_per_substep):
            energy_per_substep = energy_per_substep.squeeze()

        current_temp = (
            bc["btemp"].clone()
            if isinstance(bc["btemp"], torch.Tensor)
            else bc["btemp"]
        )
        if torch.is_tensor(current_temp):
            current_temp = current_temp.squeeze()
        current_ice = surface_ice_reservoirs[bulk_condensate_key]
        if torch.is_tensor(current_ice):
            current_ice = current_ice.squeeze()
        bulk_partial_pressure = (
            atm[bulk_condensate_key][0, 0] * atm['pres'][0, 0]
        )

        for _ in range(num_substeps):
            frost_temp = calc_Tfrost(
                bulk_partial_pressure, bulk_prop.saturation_data, Rgas_SI
            )
            if torch.is_tensor(frost_temp):
                frost_temp = frost_temp.squeeze()
            unlocked_temp = current_temp + energy_per_substep / cSurf

            if current_ice > 0.0 or unlocked_temp < frost_temp:
                sensible_energy = (frost_temp - current_temp) * cSurf
                phase_energy = energy_per_substep - sensible_energy
                current_temp = frost_temp

                latent_heat = bulk_prop.saturation_data.latent_heat(current_temp)
                mass_change = -phase_energy / latent_heat
                safe_pressure = (
                    torch.clamp(bulk_partial_pressure, min=1e-10)
                    if isinstance(bulk_partial_pressure, torch.Tensor)
                    else max(1e-10, bulk_partial_pressure)
                )
                bottom_temperature = atm["temp"][0, 0]
                max_condensation = layer_mass_for_local_pressure_change(
                    safe_pressure,
                    bottom_temperature,
                    bulk_prop.saturation_data.mu,
                    atm["dz"][0],
                )

                if mass_change < 0 and abs(mass_change) > current_ice:
                    mass_change, current_ice = -current_ice, 0.0
                    unused_energy = phase_energy + mass_change * latent_heat
                    current_temp = current_temp + unused_energy / cSurf
                elif mass_change > max_condensation:
                    mass_change = max_condensation
                    current_ice = current_ice + max_condensation
                    unused_energy = phase_energy + mass_change * latent_heat
                    current_temp = current_temp + unused_energy / cSurf
                else:
                    current_ice = current_ice + mass_change

                energy["phase_energy_change"] = (
                    energy["phase_energy_change"] - latent_heat * mass_change
                )

                if mass_change < 0:
                    energy["evaporation_energy"] = (
                        energy["evaporation_energy"]
                        - mass_change * latent_heat
                    )

                local_pressure_change = (
                    local_pressure_change_for_layer_mass(
                        -mass_change,
                        bottom_temperature,
                        bulk_prop.saturation_data.mu,
                        atm["dz"][0],
                    )
                ).squeeze()
                accumulated_local_pressure_change += local_pressure_change
                boundary_pressure_change = column_pressure_change_for_mass(
                    -mass_change,
                    options.grav,
                ).squeeze()
                accumulated_boundary_pressure_change += boundary_pressure_change
                bulk_partial_pressure += local_pressure_change
            else:
                current_temp = unlocked_temp

        dTdt_surf = (current_temp - bc["btemp"]) / dt
        surface_ice_reservoirs[bulk_condensate_key] = current_ice
        delta_pressure_bulk = (
            delta_pressure_bulk + accumulated_boundary_pressure_change
        )

        pressure_changed = (
            torch.any(accumulated_local_pressure_change != 0)
            if torch.is_tensor(accumulated_local_pressure_change)
            else accumulated_local_pressure_change != 0
        )
        if pressure_changed:
            apply_bottom_layer_pressure_change(
                accumulated_local_pressure_change
            )
            atm[bulk_condensate_key][0, 0] = (
                bulk_partial_pressure / atm["pres"][0, 0]
            )

    proposed_surface_temp = bc["btemp"] + dTdt_surf * dt
    bc["btemp"] = proposed_surface_temp
    if torch.any(bc["btemp"] < Tmin):
        print(f"Warning: Surface temp clamped to min {Tmin} K")
    if torch.any(bc["btemp"] > Tmax):
        print(f"Warning: Surface temp clamped to max {Tmax} K")
    bc["btemp"] = torch.clamp(bc["btemp"], min=Tmin, max=Tmax)
    energy["clamp_energy"] = (
        energy["clamp_energy"]
        + cSurf * (bc["btemp"] - proposed_surface_temp)
    )

    return (
        surface_ice_reservoirs,
        delta_pressure_bulk,
        pressure_dilution_factor,
        dTdt_surf,
        energy,
    )

def pay_photochem_energy_bill(
    surface_fluxes, dt, bc, cSurf,
    all_harp_condensate_keys, all_condensate_properties_list,
    bc_types, Tmin, Tmax, bulk_condensate_key, *, initial_boundary_exchange=None
):
    """Charge surface energy for vapor supplied by pressure boundaries."""
    surface_temp = bc["btemp"]
    surface_energy_change = 0.0

    for i, key in enumerate(all_harp_condensate_keys):
        if key == "x" + bulk_condensate_key or bc_types[i] != 'press':
            continue

        latent_heat = all_condensate_properties_list[
            i
        ].saturation_data.latent_heat(surface_temp)
        species = key.removeprefix("x")
        molecular_mass = all_condensate_properties_list[
            i
        ].saturation_data.mu
        molecular_flux = surface_fluxes.get(species, 0.0)
        if initial_boundary_exchange:
            molecular_flux += initial_boundary_exchange.get(species, 0.0) / dt
        # A positive boundary flux evaporates condensate from the external
        # reservoir; a negative flux deposits vapor back into it.
        vapor_mass_change = molecular_flux_to_mass_change(
            molecular_flux,
            molecular_mass,
            dt,
        )
        energy_change = -vapor_mass_change * latent_heat
        surface_energy_change += energy_change
        bc["btemp"] += energy_change / cSurf

    surface_temp_before_clamp = bc["btemp"].clone()
    if torch.any(bc["btemp"] < Tmin):
        print(f"Warning: Surface temperature clamped to {Tmin} K after photochem.")
    elif torch.any(bc["btemp"] > Tmax):
        print(f"Warning: Surface temperature clamped to {Tmax} K after photochem.")
    bc["btemp"] = torch.clamp(bc["btemp"], min=Tmin, max=Tmax)
    clamp_energy = cSurf * (bc["btemp"] - surface_temp_before_clamp)

    # Surface sensible loss and vapor phase gain are an internal transfer.
    vapor_phase_energy_change = -surface_energy_change
    return surface_energy_change, clamp_energy, vapor_phase_energy_change

if __name__ == "__main__":
    #plot_outputs("outputs_int.txt", 20, 20)  # Change window_size as needed
    plot_outputs("outputs_intermediate_aeroscale0.1_radius0.1um_constz_eartht_blankout_sulfur.txt", 20, 0)  # Change window_size as needed
    #plot_pt_history("outputs_intermediate_aeroscale0.1_radius0.1um_constz_eartht_blankout_sulfur.txt", "outputs_pt_int.png", "temp")
    #plot_pt_history("outputs_int.txt", "outputs_pt_int.png", "xH2SO4aer")
    #plot_pt_history("outputs_int.txt", "outputs_pt_int.png", "xS8aer")
    #plot_pt_history("outputs_int.txt", "outputs_pt_int.png", "xSO2")
    #plot_precip_history("outputs_int.txt", 20, 20)
