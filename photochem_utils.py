#! /user/bin/env python3
import numpy as np
from photochem.io import evo_read_evolve_output
import torch
from photochem import EvoAtmosphere
from matplotlib import pyplot as plt
import pandas as pd
import math
import yaml

from amars_rt import layer2level, Layer2LevelOptions, layer2level_1var, calc_p_den_scaleheight
from pyharp import (
    constants,
    calc_dz_hypsometric
)

torch.set_default_dtype(torch.float64)

# Constants for interpolation options (used in layer2level)
k2ndOrder = 2
k4thOrder = 4
kExtrapolate = 0
kConstant = 1

kb_cgs = 1.380649e-16  # Boltzmann constant in erg/K

import os
import contextlib
import tempfile


def thermo_reference_segment(thermo):
    """Find the fit interval used at the standard reference temperature."""
    edges = thermo["temperature-ranges"]
    return next(
        ((lower, upper, row) for lower, upper, row in zip(edges, edges[1:], thermo["data"])
         if lower <= 298.15 < upper),
        None,
    )


def prepare_photochem_mechanism(source, run_directory, case_name):
    """Update inherited Zahnle gas fits while preserving the case's chemistry."""
    try:
        from photochem import zahnle_earth
        from photochem.utils import check_thermo_continuity, make_thermo_continuous
    except ImportError as exc:
        raise RuntimeError("AMARS requires Photochem 0.9.3") from exc

    with open(source) as stream:
        mechanism = yaml.safe_load(stream)
    with open(zahnle_earth) as stream:
        zahnle_species = {species["name"]: species for species in yaml.safe_load(stream)["species"]}

    updated = []
    for species in mechanism["species"]:
        thermo = species.get("thermo")
        upstream = zahnle_species.get(species["name"], {})
        upstream_thermo = upstream.get("thermo")
        if (
            species.get("condensate")
            or not thermo or not upstream_thermo
            or species.get("composition") != upstream.get("composition")
            or thermo["model"] != upstream_thermo["model"]
        ):
            continue
        current_segment = thermo_reference_segment(thermo)
        upstream_segment = thermo_reference_segment(upstream_thermo)
        # Identify the inherited reference fit that predates Zahnle's
        # separate low-temperature segment.
        if (
            current_segment and upstream_segment
            and current_segment[0] < upstream_segment[0]
            and current_segment[1:] == upstream_segment[1:]
        ):
            species["thermo"] = upstream_thermo
            updated.append(species["name"])

    corrections = []
    if check_thermo_continuity(mechanism):
        mechanism, corrections = make_thermo_continuous(mechanism)
    if not updated and not corrections:
        return source

    destination = os.path.join(
        run_directory, f"{case_name}.{os.path.basename(source)}.photochem-0.9.3.yaml"
    )
    with open(destination, "w") as stream:
        yaml.safe_dump(mechanism, stream, sort_keys=False)
    print(
        f"Wrote {destination} with {len(updated)} upstream Zahnle gas fits "
        f"and {len(corrections)} additional fit continuity adjustments"
    )
    return destination


@contextlib.contextmanager
def suppress_fortran_output():
    """Suppress stdout/stderr at the OS file descriptor level (works for Fortran)."""
    with open(os.devnull, 'w') as devnull:
        old_stdout_fd = os.dup(1)
        old_stderr_fd = os.dup(2)
        os.dup2(devnull.fileno(), 1)
        os.dup2(devnull.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(old_stdout_fd, 1)
            os.dup2(old_stderr_fd, 2)
            os.close(old_stdout_fd)
            os.close(old_stderr_fd)

#ptop in pascals
#this function is not used
def calc_dp_hypsometric_fromtop(alt, temp, g_ov_R, ptop):
    nlyr = alt.size(0)
    l2l = Layer2LevelOptions(order = k2ndOrder)
    alt_levels = layer2level_1var(alt, l2l)
    dz_levels = alt_levels[1:nlyr+1] - alt_levels[:nlyr]
    dlnp = (g_ov_R / temp) * dz_levels * 1000
    
    lnp = torch.zeros_like(alt)
    lnp[-1] = math.log(ptop)
    for i in range(nlyr-1, 0, -1):
        lnp[i-1] = lnp[i] + dlnp[i-1]
    
    #print(alt_levels)
    p = np.exp(lnp)

#pbot in bar
#g_ov_R is same length as alt, but gets trimmed by 1
#rn, this function is not used
def calc_p_hypsometric(alt, temp, g_ov_R, pbot):
    alt = torch.tensor(alt)
    nlyr = alt.size(0)
    pbot *= 1e5
    g_ov_R = g_ov_R[1:]
    l2l = Layer2LevelOptions(order = k2ndOrder)
    temp = torch.tensor(temp)
    temp_levels = layer2level_1var(temp, l2l)
    temp_levels = temp_levels[1:-1]
    dz_btwn_layer_centers = alt[1:] - alt[:-1]
    dlnp = (g_ov_R / temp_levels) * dz_btwn_layer_centers * 1000
    
    lnp = torch.zeros(len(alt))
    lnp[0] = math.log(pbot)
    for i in range(1, nlyr):
        lnp[i] = lnp[i-1] - dlnp[i-1]

    p = torch.exp(lnp)
    return p 

def plot_chem_each_timestep_pressure(pc, options):
    import matplotlib.pyplot as plt

    if not hasattr(plot_chem_each_timestep_pressure, "fig"):
        plot_chem_each_timestep_pressure.fig, axs = plt.subplots(1, 3, figsize=[12, 4], dpi=100)
        plot_chem_each_timestep_pressure.ax1 = axs[0]
        plot_chem_each_timestep_pressure.ax2 = axs[1]
        plot_chem_each_timestep_pressure.ax3 = axs[2]
        plt.ion()
        plt.show(block=False)

    fig = plot_chem_each_timestep_pressure.fig
    ax1 = plot_chem_each_timestep_pressure.ax1
    ax2 = plot_chem_each_timestep_pressure.ax2
    ax3 = plot_chem_each_timestep_pressure.ax3

    ax1.cla()
    ax2.cla()
    ax3.cla()

    sol = pc.mole_fraction_dict()
    species = ['SO2','SO2aer','H2SO4','H2SO4aer', 'H2O','H2Oaer','CO2','CO2aer']
    N2 = calc_brunt_vaisala_frequency(pc.var.temperature, pc.wrk.pressure/10, options)

    # Plot T-P profile
    if hasattr(pc.var, "temperature") and hasattr(pc.wrk, "pressure"):
        ax1.plot(pc.var.temperature, pc.wrk.pressure/1e6, color='k')
        ax1.set_xlabel('Temperature (K)')
        ax1.set_ylabel('Pressure (bar)')
        ax1.set_yscale('log')
        ax1.invert_yaxis()
        ax1.grid(alpha=0.4)
        ax1.set_title('T-P Profile')

    # Plot chemistry
    for i, sp in enumerate(species):
        ax2.plot(sol[sp], sol['pressure']/1e6, c='C'+str(i), label=sp)
        if sp+'aer' in pc.dat.species_names[:pc.dat.np]:
            ind = pc.dat.species_names.index(sp+'aer')
            saturation = pc.dat.particle_sat[ind].sat_pressure
            mix = [pc.var.cond_params[ind].RHc*saturation(T)/pc.wrk.pressure[j] for j,T in enumerate(pc.var.temperature)]
            ax2.plot(mix, pc.wrk.pressure/1e6, c='C'+str(i), ls='--', alpha=0.7)

    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.invert_yaxis()
    ax2.grid(alpha=0.4)
    ax2.set_xlim(1e-20, 1e3)
    ax2.set_ylabel('Pressure (bar)')
    ax2.set_xlabel('Mixing ratio')
    ax2.legend(ncol=1, bbox_to_anchor=(1, 1.0), loc='upper left')
    ax2.set_title('Chemistry')
    ax2.text(0.02, 1.04, f't = {pc.wrk.tn:.2e} s', size=15, ha='left', va='bottom', transform=ax2.transAxes)

        # --- Brunt-Väisälä Frequency ---
    ax3.plot(N2.squeeze()*1e4, pc.wrk.pressure/1e6, color='k')
    ax3.axvline(x=0, color='r', linestyle='--')
    ax3.set_xlabel('1e4 * Brunt-Väisälä Frequency (N²) [s⁻²]')
    ax3.set_ylabel('Pressure (bar)')
    ax3.set_yscale('log')
    ax3.invert_yaxis()
    ax3.grid(alpha=0.4)
    ax3.set_title('Brunt-Väisälä Frequency')

    fig.tight_layout()
    fig.canvas.draw()
    plt.pause(0.001)  # <-- This line allows KeyboardInterrupt to be processed

def plot_chem_each_timestep_alt(pc, options, photo_info, atm_alt):
    import matplotlib.pyplot as plt
    photo_alt_grid = photo_info["alt"]
    photo_press = photo_info["press"]

    if not hasattr(plot_chem_each_timestep_alt, "fig"):
        plot_chem_each_timestep_alt.fig, axs = plt.subplots(1, 3, figsize=[12, 4], dpi=100)
        plot_chem_each_timestep_alt.ax1 = axs[0]
        plot_chem_each_timestep_alt.ax2 = axs[1]
        plot_chem_each_timestep_alt.ax3 = axs[2]
        plt.ion()
        plt.show(block=False)

    fig = plot_chem_each_timestep_alt.fig
    ax1 = plot_chem_each_timestep_alt.ax1
    ax2 = plot_chem_each_timestep_alt.ax2
    ax3 = plot_chem_each_timestep_alt.ax3

    ax1.cla()
    ax2.cla()
    ax3.cla()

    sol = pc.mole_fraction_dict()
    species = ['SO2','SO2aer','H2SO4','H2SO4aer', 'H2O','H2Oaer','CO2','CO2aer','H2']
    N2 = calc_brunt_vaisala_frequency_alt(pc.var.temperature, photo_info, options, atm_alt)

    # Plot T-P profile
    if hasattr(pc.var, "temperature") and hasattr(pc.wrk, "pressure"):
        ax1.plot(pc.var.temperature, photo_alt_grid, color='k')
        ax1.set_xlabel('Temperature (K)')
        ax1.set_ylabel('Altitude [km]')
        #ax1.set_yscale('log')
        #ax1.invert_yaxis()
        ax1.grid(alpha=0.4)
        ax1.set_title('T-P Profile')

    # Plot chemistry
    for i, sp in enumerate(species):
        ax2.plot(sol[sp], photo_alt_grid, c='C'+str(i), label=sp)
        if sp+'aer' in pc.dat.species_names[:pc.dat.np]:
            ind = pc.dat.species_names.index(sp+'aer')
            saturation = pc.dat.particle_sat[ind].sat_pressure
            mix = [pc.var.cond_params[ind].RHc*saturation(T)/pc.wrk.pressure[j] for j,T in enumerate(pc.var.temperature)]
            ax2.plot(mix, photo_alt_grid, c='C'+str(i), ls='--', alpha=0.7)

    ax2.set_xscale('log')
    #ax2.set_yscale('log')
    #ax2.invert_yaxis()
    ax2.grid(alpha=0.4)
    ax2.set_xlim(1e-20, 1e3)
    ax2.set_ylabel('Altitude [km]')
    ax2.set_xlabel('Mixing ratio')
    ax2.legend(ncol=1, bbox_to_anchor=(1, 1.0), loc='upper left')
    ax2.set_title('Chemistry')
    ax2.text(0.02, 1.04, f't = {pc.wrk.tn:.2e} s', size=15, ha='left', va='bottom', transform=ax2.transAxes)

        # --- Brunt-Väisälä Frequency ---
    ax3.plot(N2.squeeze()*1e4, photo_alt_grid, color='k')
    ax3.axvline(x=0, color='r', linestyle='--')
    ax3.set_xlabel('1e4 * Brunt-Väisälä Frequency (N²) [s⁻²]')
    ax3.set_ylabel('Altitude [km]')
    #ax3.set_yscale('log')
    #ax3.invert_yaxis()
    ax3.grid(alpha=0.4)
    ax3.set_title('Brunt-Väisälä Frequency')

    fig.tight_layout()
    fig.canvas.draw()
    plt.pause(0.001)  # <-- This line allows KeyboardInterrupt to be processed

#this function is for checking to make sure k_cond is keep the vapor pressure of the condensate near the SVP (rh=1)
def plot_rh_each_timestep(pc, fig, axs):
    axs.cla()

    sol = pc.mole_fraction_dict()
    species = ['SO2']

    # Plot chemistry
    for i, sp in enumerate(species):
        if sp+'aer' in pc.dat.species_names[:pc.dat.np]:
            ind = pc.dat.species_names.index(sp+'aer')
            saturation = pc.dat.particle_sat[ind].sat_pressure
            mix = [pc.var.cond_params[ind].RHc*saturation(T)/pc.wrk.pressure[j] for j,T in enumerate(pc.var.temperature)]
            axs.plot(sol[sp]/mix, pc.wrk.pressure/1e6, c='C'+str(i), ls='--', alpha=0.7)
            axs.invert_yaxis()
            axs.set_xlabel('Relative Humidity')
            axs.set_ylabel('Pressure (bar)')
            axs.set_yscale('log')
            print(sol[sp]/mix)


    fig.canvas.draw()
    plt.pause(0.001)  # <-- This line allows KeyboardInterrupt to be processed

#initializes the harp xfrac from photochem init file
def config_x_atm_from_photochem(atm, photo_intermediate_filename, pchem_species_dict, harp_species_dict):
    photo_data = load_atmosphere_file(photo_intermediate_filename)

    #interpolate the photochem data to match the number of layers in the harp model
    for pchem_key, harp_key in zip(pchem_species_dict, harp_species_dict):
        if pchem_key in photo_data:
            # Perform interpolation to match the harp pressure grid
            interpolated_values = np.interp(
                atm["alt"].squeeze().cpu().numpy(),
                np.array(photo_data["alt"]) * 1e3,  # convert km to m
                np.array(photo_data[pchem_key]) 
            )

            # Save the interpolated values to atm[harp_key]
            atm[harp_key] = torch.tensor(interpolated_values).unsqueeze(0)





def configure_particle_condensation(
    pc,
    pchem_k_cond,
    pchem_k_evap,
    pchem_smooth_factor,
    amars_condensate_keys,
):
    """Give AMARS exclusive control of its configured condensates."""
    amars_particles = {
        harp_key.removeprefix("x") + "aer"
        for harp_key in amars_condensate_keys
    }
    particle_names = list(pc.dat.species_names[:pc.dat.np])

    missing_particles = amars_particles.difference(particle_names)
    if missing_particles:
        missing = ", ".join(sorted(missing_particles))
        raise ValueError(
            f"AMARS condensates have no matching Photochem particles: {missing}"
        )

    for particle_name, params in zip(particle_names, pc.var.cond_params):
        params.smooth_factor = pchem_smooth_factor
        if particle_name in amars_particles:
            params.k_cond = 0.0
            params.k_evap = 0.0
        else:
            params.k_cond = pchem_k_cond
            params.k_evap = pchem_k_evap


def clear_bulk_particle_from_initial_state(x_atm_all, bulk_condensate_key):
    """Remove the particle phase that AMARS does not evolve."""
    if not bulk_condensate_key:
        return

    particle = bulk_condensate_key.removeprefix("x") + "aer"
    if particle not in x_atm_all:
        raise KeyError(f"Photochem state is missing bulk particle {particle}")
    x_atm_all[particle] = torch.zeros_like(x_atm_all[particle])


def close_bulk_condensate_boundary(pc, bulk_condensate_key, input_profile):
    """Let AMARS, rather than a fixed-pressure boundary, move bulk mass."""
    if not bulk_condensate_key:
        return

    species = bulk_condensate_key.removeprefix("x")
    species_names = list(pc.dat.species_names[:pc.dat.nq])
    if species not in species_names:
        raise ValueError(
            f"Bulk condensate {species} is not an evolved Photochem species"
        )

    species_index = species_names.index(species)
    input_bottom_density = input_profile[species][0] * input_profile["den"][0]

    # Photochem applies a pressure boundary while constructing the model,
    # overwriting the input bottom cell. Restore that cell before changing the
    # boundary so this handoff neither creates nor removes bulk condensate.
    pc.set_lower_bc(species, "flux", flux=0.0)
    state = pc.wrk.usol.copy()
    state[species_index, 0] = input_bottom_density
    pc.wrk.usol = state


def photochem_openmp_threads(threads):
    """Limit native OpenMP threads during the chemistry integration."""
    if threads == 1:
        return contextlib.nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise RuntimeError("runtime.photochem_threads above 1 requires threadpoolctl") from exc

    # Photochem can share an OpenMP runtime with PyTorch, whose thread
    # setting overrides OMP_NUM_THREADS. Restore that setting after evolve.
    return threadpool_limits(limits=threads, user_api="openmp")


def run_photochem_onestep_andplot(
    x_atm_all,
    options,
    photo_binary_filename,
    photo_intermediate_filename,
    atm,
    dt_photo,
    do_plot,
    photo_settings_yaml_filename,
    photochem_rxn_file,
    cond_pchem_name,
    pchem_sun_spectrum_file,
    pchem_k_cond,
    pchem_k_evap,
    pchem_smooth_factor,
    pressure_dilution_factor,
    photo_keys,
    harp_keys,
    amars_condensate_keys,
    bulk_condensate_key,
    *,
    photochem_threads=1,
    initial_boundary_exchange=None,
    forecast_output=None,
):
    profile_dir = os.path.dirname(os.path.abspath(photo_intermediate_filename))
    with tempfile.TemporaryDirectory(dir=profile_dir) as work_dir:
        working_atmosphere = os.path.join(work_dir, "atmosphere.txt")
        update_photochem_all(
            photo_intermediate_filename,
            atm,
            x_atm_all,
            photo_settings_yaml_filename,
            photochem_rxn_file,
            pchem_sun_spectrum_file,
            pressure_dilution_factor,
            photo_keys,
            harp_keys,
            output_filepath=working_atmosphere,
        )
        photo_atm_data = load_atmosphere_file(working_atmosphere)
        photo_alt_grid = photo_atm_data["alt"]

        pc = EvoAtmosphere(
            photochem_rxn_file,
            photo_settings_yaml_filename,
            pchem_sun_spectrum_file,
            working_atmosphere,
        )

        pc.var.verbose = 1
        pc.var.atol = 1e-18
        pc.var.upwind_molec_diff = True

        configure_particle_condensation(
            pc,
            pchem_k_cond,
            pchem_k_evap,
            pchem_smooth_factor,
            amars_condensate_keys,
        )
        close_bulk_condensate_boundary(pc, bulk_condensate_key, photo_atm_data)

        surface_fluxes_before, _ = pc.gas_fluxes()
        initial_state = pc.wrk.usol
        if initial_boundary_exchange:
            # The pressure boundary can reset the bottom cell before integration.
            # This signed column exchange is in molecules/cm², separate from fluxes.
            species_names = list(pc.dat.species_names[:pc.dat.nq])
            bottom_width_cm = 2 * (pc.var.z[0] - pc.var.bottom_atmos)
            initial_exchange = {}
            for species in initial_boundary_exchange:
                index = species_names.index(species)
                input_bottom_density = photo_atm_data[species][0] * photo_atm_data["den"][0]
                initial_exchange[species] = (
                    initial_state[index, 0] - input_bottom_density
                ) * bottom_width_cm

        output_times = np.array([dt_photo]) if forecast_output is None else forecast_output["times"]
        with photochem_openmp_threads(photochem_threads), suppress_fortran_output():
            success = pc.evolve(
                photo_binary_filename, 0.0, initial_state,
                output_times, overwrite=True,
            )
        if not success:
            raise RuntimeError(f"Photochem failed to advance the requested {dt_photo:g} seconds")
        surface_fluxes_after, _ = pc.gas_fluxes()
        pc.out2atmosphere_txt(working_atmosphere, overwrite=True)
        os.replace(working_atmosphere, photo_intermediate_filename)
        if initial_boundary_exchange:
            initial_boundary_exchange.update(initial_exchange)

    surface_fluxes = {
        species: 0.5 * (
            surface_fluxes_before.get(species, 0.0)
            + surface_fluxes_after.get(species, 0.0)
        )
        for species in surface_fluxes_before.keys() | surface_fluxes_after.keys()
    }

    if do_plot:
        #plot_chem_each_timestep_pressure(pc, options)
        atm_alt = atm["alt"][0,:]
        plot_chem_each_timestep_alt(pc, options, photo_atm_data, atm_alt)
    
    #need to modify the enclosing function argument to pass fig and axs before using the below rh plotter
    #plot_rh_each_timestep(pc, fig, axs)

    #right now we do not clip because this would cause major mass conservation issues, better to just let the model crash
    #clip the photochem values to keep them within bounds
    '''
    if np.any(pc.wrk.usol < 0):
        print("WARNING: Negative mixing ratios detected! Clipping it to 1.0e-100, which violates conservation of mass. You should be very cautious about trusting the results of this run...")
    
        # Get arrays of indices for species and layers where usol is negative
        species_indices, layer_indices = np.where(pc.wrk.usol < 0)
    
        for sp_idx, lay_idx in zip(species_indices, layer_indices):
            sp_name = pc.dat.species_names[sp_idx]
            p_val = pc.wrk.pressure[lay_idx]
        
            missing_usol = abs(pc.wrk.usol[sp_idx, lay_idx])
            pp_needed = missing_usol * p_val
        
            print(f"Species {sp_name}, Layer {lay_idx}: usol = {pc.wrk.usol[sp_idx, lay_idx]:.2e}, Partial Pressure artificially added: {pp_needed:.2e}")
    '''
    #pc.wrk.usol = np.maximum(pc.wrk.usol, 1.0e-100)
    
    pl_cond = pc.production_and_loss(cond_pchem_name, pc.wrk.usol)
    cond_production = pl_cond.production.sum(axis=1)
    cond_loss = pl_cond.loss.sum(axis=1)

    #updating atm pressure to match what photochem calculates
    p_pchem = pc.wrk.pressure
    dens_pchem = pc.wrk.density
    new_p_on_atm = np.interp(atm['alt'].squeeze().numpy()/1000,
        photo_alt_grid,
        p_pchem
    )
    atm['pres'] = torch.tensor(new_p_on_atm.copy()).unsqueeze(0)/10

    if forecast_output is not None:
        solution = evo_read_evolve_output(photo_binary_filename)
        surface_samples = [surface_fluxes_before]
        initial_cond = pc.production_and_loss(cond_pchem_name, initial_state)
        loss_samples = [initial_cond.loss.sum(axis=1)]
        production_samples = [initial_cond.production.sum(axis=1)]
        for index in range(len(solution["time"]) - 1):
            pc.wrk.usol = np.asfortranarray(solution["usol"][..., index])
            surface, _ = pc.gas_fluxes()
            surface_samples.append(surface)
            sample_cond = pc.production_and_loss(cond_pchem_name, pc.wrk.usol)
            loss_samples.append(sample_cond.loss.sum(axis=1))
            production_samples.append(sample_cond.production.sum(axis=1))
        surface_samples.append(surface_fluxes_after)
        loss_samples.append(cond_loss)
        production_samples.append(cond_production)
        forecast_output.update(
            solution=solution,
            surface_samples=surface_samples,
            loss_samples=np.stack(loss_samples),
            production_samples=np.stack(production_samples),
            particle_count=pc.dat.np,
        )

    return (
        photo_alt_grid,
        cond_loss,
        cond_production,
        dens_pchem,
        atm,
        surface_fluxes,
    )

#only difference is that it does not save
def run_photochem_init(x_atm_all, options, photo_binary_filename, photo_intermediate_filename, atm, dt_photo, do_plot, photo_settings_yaml_filename, photochem_rxn_file, cond_pchem_name):

    pc = EvoAtmosphere(
    photochem_rxn_file,
    photo_settings_yaml_filename,
    'Sun_3.5Ga.txt',
    photo_intermediate_filename
    )

    pc.var.verbose = 1
    pc.var.atol = 1e-18
    pc.var.upwind_molec_diff = True

    # Change particle free params
    for i in range(pc.dat.np):
        pc.var.cond_params[i].smooth_factor = 10 # Bigger numbers help integration converge.
        pc.var.cond_params[i].k_evap = 0 # Evaporation rate constant
        pc.var.cond_params[i].k_cond = 10000 # Condensation rate constant

    tstart = 0.0
    #evolve the atmosphere by dt_photo seconds
    with suppress_fortran_output():
        pc.evolve(photo_binary_filename, tstart, pc.wrk.usol, np.array([dt_photo]), overwrite=True)

    #dens_hydro = pc.wrk.pressure/(pc.var.temperature * kb_cgs)
    dens_hydro = pc.wrk.density

    pl_cond = pc.production_and_loss(cond_pchem_name, pc.wrk.usol)
    cond_production = pl_cond.production.sum(axis=1)
    cond_loss = pl_cond.loss.sum(axis=1)

    print(dir(pc.var))
    print(dir(pc.wrk))

    return dens_hydro, cond_loss, cond_production

def interp_pl_to_atm_grid(atm_alt, photo_alt_grid, cond_loss, cond_production):
    atm_alt = atm_alt.detach().cpu().numpy().flatten() if hasattr(atm_alt, "detach") else np.array(atm_alt).flatten()
    atm_alt = atm_alt/1e3
    photo_alt_grid =photo_alt_grid

    #convert from molecules/cm^3/s to molecules/m^3/s
    interp_cond_loss = np.interp(atm_alt, photo_alt_grid, cond_loss) * 1e6
    interp_cond_production = np.interp(atm_alt, photo_alt_grid, cond_production) * 1e6

    return interp_cond_loss, interp_cond_production

def make_atmosphere_z_grid_from_yaml(yaml_path):
    # Load YAML
    with open(yaml_path, 'r') as f:
        settings = yaml.safe_load(f)
    grid = settings['atmosphere-grid']
    z_bot = float(grid['bottom'])/1e5   #convert to km
    z_top = float(grid['top'])/1e5      #convert to km
    nlyr = int(grid['number-of-layers'])

    # Edges of layers
    z_levels = np.linspace(z_bot, z_top, nlyr + 1)
    # Layer center heights
    z_centers = 0.5 * (z_levels[:-1] + z_levels[1:])
    return z_centers, z_levels

#ASSUMES ALL SPECIES PASSED IN ARE 0 BESIDES H2O, WHICH IS AT SATURATION AT INITIAL TEMP
#pres input is in pa
def initialize_species_profiles(species_keys, temp, pres, condensate_properties, aero_new_radius, blank_value=1e-40):
    n_layers = len(temp)
    species_profiles = {}
    blank_array = np.full(n_layers, blank_value)
    for key in species_keys:
        if key.upper() == "H2O":
            # Initialize H2O to saturation mixing ratio profile
            species_profiles[key] = condensate_properties.saturation_data.sat_pressure(temp) / pres
        elif key.upper() == "CO2":
            species_profiles[key] = 1 - species_profiles["H2O"]
        elif key.lower().endswith("_r"):
            species_profiles[key] = np.full(n_layers, aero_new_radius)
        else:
            species_profiles[key] = blank_array.copy()
    return species_profiles


#ASSUMES ALL SPECIES PASSED IN ARE 0 BESIDES H2O, WHICH IS AT SATURATION AT INITIAL TEMP, and CO2
#pres input is in pa
def initialize_species_profiles_to0(all_keys, keys_to_init, temp, pres, condensate_properties, aero_new_radius, default_aero_radius, H2mr, blank_value=1e-40):
    n_layers = len(temp)
    species_profiles = {}
    blank_array = np.full(n_layers, blank_value)

    for key in all_keys:
        if key in ["alt", "temp", "press", "den", "eddy"]:
            continue
        if key not in keys_to_init:
            if key.lower().endswith("_r"):
                species_profiles[key] = np.full(n_layers, default_aero_radius)
            else:
                species_profiles[key] = blank_array.copy()

    for key in keys_to_init:
        if key.upper() == "H2O":
            # Initialize H2O to saturation mixing ratio profile
            species_profiles[key] = condensate_properties.saturation_data.sat_pressure(temp) / pres
        elif key.lower().endswith("_r"):
            species_profiles[key] = np.full(n_layers, aero_new_radius)
        elif key.upper() == "H2":
            species_profiles[key] = np.full(n_layers, H2mr)
    if "CO2" in [k.upper() for k in keys_to_init]:
        # Subtract all initialized species except those ending with _r and CO2 itself
        subtract = np.zeros(n_layers)
        for k in keys_to_init:
            if k.upper() != "CO2" and not k.lower().endswith("_r"):
                subtract += species_profiles[k]
        species_profiles["CO2"] = 1 - subtract

    return species_profiles

#create a new atmosphere file from scratch, in the same format that Nick uses in photochem
def init_photochem_profiles(photo_intermediate_filename, yaml_path, lapserate_lower, lapserate_upper, Tsurf, T_min, options, keys_to_init, water_condensate_properties, aero_new_radius, kzz, default_aero_radius, H2mr, photochem_rxn_file):
    #old_chem_atmosphere_data = load_atmosphere_file(photo_intermediate_filename)
    
    # Compute new altitude grid at layer centers
    z_centers, z_levels = make_atmosphere_z_grid_from_yaml(yaml_path)
    temp = Tsurf - lapserate_lower * z_centers
    # Find where temp first hits T_min
    below_min = temp < T_min
    if np.any(below_min):
        first_min_idx = np.argmax(below_min)
        temp[first_min_idx:] = T_min + lapserate_upper * (z_centers[first_min_idx:] - z_centers[first_min_idx])
    temp = np.maximum(temp, T_min)

    z_centers_tensor = torch.from_numpy(z_centers).unsqueeze(0).to(torch.float64)
    temp_tensor = torch.from_numpy(temp).unsqueeze(0).to(torch.float64)
    #the below is essentially only used as a guess for calculating total atmospheric mass
    p, dens = calc_p_den_scaleheight(z_centers_tensor, temp_tensor, options)

    atmosphere_dict={
        "alt": z_centers,
        "temp": temp,
        "press": p/1e6, #convert dynes/cm^2 to bar
        "den": dens,
        "eddy": np.ones_like(dens) * kzz                       
    }

    #need to read the species keys in from zahnle file
    with open(photochem_rxn_file, 'r') as file:
        data = yaml.safe_load(file)

    #getting gas species names
    species_names = [species.get('name') for species in data.get('species')]
    species_entries = {
        name: np.ones_like(z_centers) * 1e-40
        for name in species_names
    }
    atmosphere_dict.update(species_entries)
    
    #getting particle names and their radius
    particle_names = [particle.get('name') for particle in data.get('particles')]
    particle_entries = {}
    for name in particle_names:
        particle_entries[name] = np.ones_like(z_centers) * 1e-40 
    
        radius_key = name + "_r"
        particle_entries[radius_key] = np.ones_like(z_centers) * 1e-40 # Use the same placeholder for consistency

    atmosphere_dict.update(particle_entries)


    #converting p from dynes/cm^2 to Pa
    all_keys = atmosphere_dict.keys()
    species_profiles = initialize_species_profiles_to0(all_keys, keys_to_init, temp, p/10, water_condensate_properties, aero_new_radius, default_aero_radius, H2mr, blank_value=1e-40)

    updates = {}
    for species, profile in species_profiles.items():
        updates[species] = profile

    modify_atmospheric_parameters(
        atmosphere_dict,
        updates,
        output_filepath=photo_intermediate_filename
    )

    print(f'Writing new atmosphere file to {photo_intermediate_filename}')

    return z_levels

def update_photochem_all(
    photo_intermediate_filename,
    new_atm,
    x_atm_all,
    photo_settings_yaml_filename,
    photochem_rxn_file,
    pchem_sun_spectrum_file,
    pressure_dilution_factor,
    photo_keys,
    harp_keys,
    *,
    output_filepath=None,
):
    # need to write pchem zgrid the first time before this is called
    old_chem_atmosphere_data = load_atmosphere_file(photo_intermediate_filename)

    def _to_1d_np(arr):
        if hasattr(arr, "detach"):
            arr = arr.detach().cpu().numpy()
        elif hasattr(arr, "cpu"):
            arr = arr.cpu().numpy()
        return np.asarray(arr).squeeze()

    old_alt = np.asarray(old_chem_atmosphere_data["alt"]).squeeze()
    new_alt = _to_1d_np(new_atm["alt"]) / 1e3  # m -> km

    new_temp_src = _to_1d_np(new_atm["temp"])
    new_pres_src = _to_1d_np(new_atm["pres"])
    dilution_src = _to_1d_np(pressure_dilution_factor)

    # Interpolate model state onto the photochem grid
    new_temp = np.interp(old_alt, new_alt, new_temp_src)
    new_pres = np.interp(old_alt, new_alt, new_pres_src)
    new_dilution = np.interp(old_alt, new_alt, dilution_src)

    # Number density in #/cm^3 from ideal gas law
    k_B = 1.380649e-23  # J/K
    new_den = (new_pres / (k_B * new_temp)) / 1.0e6

    updates = {
        "temp": new_temp,
        "den": new_den,
    }


    for photo_key, harp_key in zip(photo_keys, harp_keys):
        if harp_key in new_atm and photo_key in x_atm_all:
            interpolated_values = np.interp(
                old_alt,
                new_alt,
                _to_1d_np(new_atm[harp_key]),
            )
            x_atm_all[photo_key] = torch.tensor(interpolated_values).unsqueeze(0)
            updates[photo_key] = _to_1d_np(x_atm_all[photo_key])

    mapped_photo_keys = set(photo_keys)
    for key in [k for k in x_atm_all if k not in mapped_photo_keys]:
        x_atm_all[key] = x_atm_all[key] * new_dilution #only dilute the trace species not in atm, which have not been diluted yet

    for key in x_atm_all:
        updates[key] = _to_1d_np(x_atm_all[key])

    modify_atmospheric_parameters(
        old_chem_atmosphere_data,
        updates,
        output_filepath=photo_intermediate_filename if output_filepath is None else output_filepath,
    )

def calc_dxdt(photo_den, photo_binary_filename, photo_intermediate_filename, dt_photo):
    """
    Calculates the dx/dt for all species in the photochem binary file.
    The output dict uses the keys from the header of the loaded atmosphere file.
    """

    dxdt_dict = {}
    old_x_values = load_atmosphere_file(photo_intermediate_filename)

    # Read the photochem binary file
    sol = evo_read_evolve_output(photo_binary_filename)
    # Extract all species names from the binary file
    species_names = sol['species_names']

    updates_photo = {}

    for i, key in enumerate(species_names):
        updates_photo[key] = sol['usol'][i, :, -1]  # Last time step for the species

    # Calculate dxdt for all species present in the old atmosphere file
    for key in species_names:
        if key in old_x_values:
            # (x2 - x1) / dt -> positive value means increase in concentration
            #dxdt_i = ((updates_photo[key] / photo_den) - old_x_values[key]) / dt_photo
            #FIXME cmetz dirty fix, directly set the mole frac to just be the new mixing ratio
            dxdt_i = (updates_photo[key] / photo_den)
            dxdt_dict[key] = torch.tensor(dxdt_i).unsqueeze(0)  # shape [1, nlyr]

    return dxdt_dict


def load_atmosphere_file(filepath):

    """
    Load atmosphere data from a file and return it as a dictionary.
    each key in the dictionary corresponds to a species x column in the file.
    """

    atmosphere_data = {}

    try:
        with open(filepath, 'r') as file:
            # Read the first line to get the column headers
            headers = file.readline().strip().split()
            
            # Initialize the dictionary with headers as keys
            atmosphere_data = {header: [] for header in headers}

            # Read the rest of the file and populate the dictionary
            for line in file:
                # Skip empty lines
                if not line.strip():
                    continue
                
                # Split the line into values and map them to headers
                values = line.strip().split()
                for header, value in zip(headers, values):
                    atmosphere_data[header].append(float(value))  # Convert values to float

    except Exception as e:
        print(f"Error reading atmosphere file: {e}")
        return None

    return atmosphere_data

def modify_atmospheric_parameters(atmosphere_data, updates, output_filepath):
    """
    Modify multiple parameters in the atmosphere data and save the updated data to a file.

    Parameters:
        atmosphere_data (dict): Dictionary containing atmospheric data.
        updates (dict): Dictionary where keys are parameter names to update, and values are the new values.
        output_filepath (str): Path to save the updated atmosphere data.

    Returns:
        None
    """
    # Validate that all keys exist in the atmosphere data
    for key in updates:
        if key not in atmosphere_data:
            print(f"Error: Key '{key}' not found in atmosphere data.")
            return

    # Validate that the lengths of new values match the number of layers
    num_layers = len(next(iter(atmosphere_data.values())))  # Get the number of layers from any key
    for key, new_value in updates.items():
        if len(new_value) != num_layers:
            print(f"Error: New value length for key '{key}' ({len(new_value)}) does not match number of layers ({num_layers}).")
            return

    # Update the atmosphere data with the new values
    for key, new_value in updates.items():
        atmosphere_data[key] = new_value

    # Save the updated data to a file
    try:
        with open(output_filepath, 'w') as file:
            # Write the headers
            headers = " ".join(atmosphere_data.keys())
            file.write(headers + "\n")

            # Write the data rows
            for i in range(num_layers):
                row = " ".join(f"{atmosphere_data[key][i]:.8E}" for key in atmosphere_data)
                file.write(row + "\n")

    except Exception as e:
        print(f"Error saving modified atmosphere file: {e}")

#this function is not used
#input pressure is in pa, output is in km
def calc_altitude_profile(pres, temp, options):
    dz_btwn_levels = calc_dz_hypsometric(
        pres, temp, options.mean_mol_weight * options.grav / constants.Rgas
    )
    l2l = Layer2LevelOptions(order = k2ndOrder)
    dz_btwn_layers = layer2level(dz_btwn_levels, dz_btwn_levels, l2l) #interpolate the normal dz, which is dist between levels, so that we have the distance between layer centers

    dz_btwn_layers = dz_btwn_layers.numpy()[0,1:-1]
    alt_first_layer = (dz_btwn_levels[0,0].item()/2)
    altitude_profile = np.concatenate(([alt_first_layer], np.cumsum(dz_btwn_layers)))/1000      #result is in km

    return altitude_profile

def calc_potential_temperature(temperature, pressure, options, cp_on_pchem_alt, mol_weight_on_pchem_alt):
    Rd = constants.Rgas / mol_weight_on_pchem_alt
    p0 = pressure[0]
    theta = temperature * (p0 / pressure) ** (Rd / cp_on_pchem_alt)
    return theta

'''
def calc_brunt_vaisala_frequency(temperature, pressure, options):
    g = options.grav
    theta = calc_potential_temperature(temperature, pressure, options, cp_on_pchem_alt)
    Rd = constants.Rgas / options.mean_mol_weight
    
    pressure_t = torch.tensor(pressure, dtype=torch.float64).unsqueeze(0)
    temperature_t = torch.tensor(temperature, dtype=torch.float64).unsqueeze(0)
    g_ov_R = torch.full_like(pressure_t, g / Rd)

    dz = calc_dz_hypsometric(pressure_t, temperature_t, g_ov_R)
    l2l = Layer2LevelOptions(order=k2ndOrder)
    theta = torch.tensor(theta, dtype=torch.float64).unsqueeze(0)
    theta_levels = layer2level(dz, theta, l2l)
    dtheta = theta_levels[..., 1:] - theta_levels[..., :-1]

    N2 = (g / theta) * dtheta / dz
    return N2
'''

def calc_brunt_vaisala_frequency_alt(temperature, photo_info, options, atm_alt):
    g = options.grav
    pressure = np.array(photo_info["press"])*1e5
    alt = torch.tensor(photo_info["alt"])
    dz_layers = (alt[1:] - alt[:-1])*1000

    cp_np = options.cp[0,:].detach().cpu().numpy()
    mw_np = options.mean_mol_weight[0,:].detach().cpu().numpy()

    cp_on_pchem_alt = np.interp(alt,
                                atm_alt.detach().cpu().numpy()/1000,
                                cp_np
                                )
    
    mol_weight_on_pchem_alt = np.interp(alt,
                                atm_alt.detach().cpu().numpy()/1000,
                                mw_np
                                )

    theta = calc_potential_temperature(photo_info["temp"], pressure, options, cp_on_pchem_alt, mol_weight_on_pchem_alt)

    l2l = Layer2LevelOptions(order=k2ndOrder)
    dz = layer2level_1var(dz_layers, l2l)
    theta = torch.tensor(theta, dtype=torch.float64).unsqueeze(0)
    theta_levels = layer2level(dz, theta, l2l)
    dtheta = theta_levels[..., 1:] - theta_levels[..., :-1]

    N2 = (g / theta) * dtheta / dz
    return N2

'''
def plot_atmosphere_file(filepath, plot_outname, options):
    # Load data
    atmo_data = load_atmosphere_file(filepath)
    pressures = np.array(atmo_data["press"]) * 1e5  # bar to Pa
    temperatures = np.array(atmo_data["temp"])

    # Calculate Brunt-Väisälä frequency
    N2 = calc_brunt_vaisala_frequency_alt(temperatures, pressures, options)

    # Choose species to plot (edit as needed)
    species = ['S8','S8aer','SO2','SO2aer','H2SO4','H2SO4aer', 'H2O','H2Oaer','CO2','CO2aer']
    available_species = [sp for sp in species if sp in atmo_data]

    # --- NEW: Load outputs.txt for precip history ---
    try:
        df = pd.read_csv("outputs.txt")
        time_hr = df.iloc[:, 0] / 3600.0  # Convert s to hr
        precip_mmhr = df.iloc[:, 2] * 3600.0 * 1000.0  # m/s to mm/hr
        has_precip = True
    except Exception as e:
        print(f"Could not load outputs.txt for precip plot: {e}")
        has_precip = False

    # --- Make 4 subplots if precip history is available ---
    ncols = 4 if has_precip else 3
    fig, axs = plt.subplots(1, ncols, figsize=(20 if has_precip else 16, 5), dpi=100)
    ax_tp, ax_n2, ax_chem = axs[:3]

    # --- T-P Profile ---
    ax_tp.plot(temperatures, pressures/1e5, color='k')
    ax_tp.set_xlabel('Temperature (K)')
    ax_tp.set_ylabel('Pressure (bar)')
    ax_tp.set_yscale('log')
    ax_tp.invert_yaxis()
    ax_tp.grid(alpha=0.4)
    ax_tp.set_title('T-P Profile')

    # --- Brunt-Väisälä Frequency ---
    ax_n2.plot(N2.squeeze()*1e4, pressures/1e5, color='k')
    ax_n2.axvline(x=0, color='r', linestyle='--')
    ax_n2.set_xlabel('1e4 * Brunt-Väisälä Frequency (N²) [s⁻²]')
    ax_n2.set_ylabel('Pressure (bar)')
    ax_n2.set_yscale('log')
    ax_n2.invert_yaxis()
    ax_n2.grid(alpha=0.4)
    ax_n2.set_title('Brunt-Väisälä Frequency')

    # --- Chemistry ---
    for i, sp in enumerate(available_species):
        ax_chem.plot(atmo_data[sp], pressures/1e5, c=f'C{i}', label=sp)
    ax_chem.set_xscale('log')
    ax_chem.set_yscale('log')
    ax_chem.invert_yaxis()
    ax_chem.grid(alpha=0.4)
    ax_chem.set_xlim(1e-20, 1e3)
    ax_chem.set_ylabel('Pressure (bar)')
    ax_chem.set_xlabel('Mixing ratio')
    ax_chem.legend(ncol=1, bbox_to_anchor=(1, 1.0), loc='upper left')
    ax_chem.set_title('Chemistry')

    # --- Precip Rate vs Time ---
    if has_precip:
        ax_precip = axs[3]
        ax_precip.plot(time_hr[1:], precip_mmhr[1:], color='b')
        ax_precip.set_xlabel('Time (hr)')
        ax_precip.set_ylabel('Precip rate (mm/hr)')
        ax_precip.set_title('Precipitation Rate')
        ax_precip.grid(alpha=0.4)

    fig.tight_layout()
    plt.savefig(plot_outname, dpi=150, bbox_inches='tight')
'''
#useful for debugging, believe it or not
def test_whats_going_on(photo_binary_filename, photo_keys):
    sol = evo_read_evolve_output(photo_binary_filename)
    #print(sol)

    # Extract the species names and find the indices for the photochem keys
    species_names = sol['species_names']
    photo_key_indices = {key: species_names.index(key) for key in photo_keys}

    updates_photo = {}

    for key, index in photo_key_indices.items():
        usol_values = sol['usol'][index, :, -1]  # Extract the last time step for the species
        updates_photo[key] = usol_values
        print(f"{key}: {usol_values}")

def update_p_dens(
    photo_intermediate_filename,
    photo_settings_yaml_filename,
    atm,
    x_atm_all,
    photochem_rxn_file,
    pchem_sun_spectrum_file,
    photo_keys,
    harp_keys,
    bulk_condensate_key,
):

    update_photochem_all(photo_intermediate_filename, atm, x_atm_all, photo_settings_yaml_filename, photochem_rxn_file, pchem_sun_spectrum_file, torch.ones_like(atm["pres"]), photo_keys, harp_keys)

    pc = EvoAtmosphere(
        photochem_rxn_file,
        photo_settings_yaml_filename,
        pchem_sun_spectrum_file,
        photo_intermediate_filename
    )
    photo_atm_data = load_atmosphere_file(photo_intermediate_filename)
    close_bulk_condensate_boundary(pc, bulk_condensate_key, photo_atm_data)

    p_pchem = pc.wrk.pressure
    #dens_hydro = pc.wrk.pressure/(pc.var.temperature * kb_cgs)
    dens_hydro = pc.wrk.density

    photo_alt_grid = photo_atm_data["alt"]

    new_p_on_atm = np.interp(atm['alt'].squeeze().numpy()/1000,
        photo_alt_grid,
        p_pchem
    )    

    new_dens_on_atm = np.interp(atm['alt'].squeeze().numpy()/1000,
        photo_alt_grid,
        dens_hydro
    )

    atm['pres'] = torch.tensor(new_p_on_atm.copy()).unsqueeze(0)/10

    pc.out2atmosphere_txt(photo_intermediate_filename,overwrite=True)
    normalized_state = load_atmosphere_file(photo_intermediate_filename)

    for key in x_atm_all:
        if key in normalized_state:
            x_atm_all[key] = torch.tensor(
                normalized_state[key], dtype=torch.float64
            ).unsqueeze(0)

    for photo_key, harp_key in zip(photo_keys, harp_keys):
        atm[harp_key] = torch.tensor(
            np.interp(
                atm["alt"].squeeze().numpy() / 1.0e3,
                normalized_state["alt"],
                normalized_state[photo_key],
            )
        ).unsqueeze(0)
    
    return atm, new_dens_on_atm, dens_hydro, p_pchem

def update_atm_x(atm, photo_keys, harp_keys, photo_intermediate_filename):
    photo_data = load_atmosphere_file(photo_intermediate_filename)

    for photo_key, harp_key in zip(photo_keys, harp_keys):
        interpolated_values = np.interp(
            (atm["alt"]/1e3).squeeze().cpu().numpy(),
            photo_data['alt'],
            photo_data[photo_key]
        )
        atm[harp_key] = torch.tensor(interpolated_values).unsqueeze(0)  # shape [1, nlyr]

    return atm

def calc_zlevels_from_file(infile):
    zlevels = []
    data = load_atmosphere_file(infile)
    alt = data["alt"]
    dz = alt[1] - alt[0]
    zlevels.append(alt[0] - dz/2)
    for l in range(len(alt)):
        zlevels.append(zlevels[l] + dz)
    
    return zlevels

# Example usage
if __name__ == "__main__":
    #old_filepath = "atmosphere_init.txt"
    #atmosphere_data = load_atmosphere_file(old_filepath)
    
    #new_value = np.ones(len(atmosphere_data["press"])) * 1e-5
    #modify_atmosphere_parameter(atmosphere_data, key="H2SO4aer_r", new_value=new_value, output_filepath='atmosphere_init.txt')

    #setup_presure_grid(nlyr=len(atmosphere_data["press"]), pbot=0.5, ptop=1e-7)

    #file_to_plot = 'atmosphere_intermediate.txt'
    #plot_outname = 'atmosphere_int.png'
    #plot_atmosphere_file('atmosphere_intermediate.txt', plot_outname, options)
    #pchem_species_dict = ['CO2','H2O','SO2','S8aer', 'H2SO4aer']
    #pchem_species_dict = ['CO2','H2O','SO2','S8aer', 'H2SO4aer']
    #test_whats_going_on('atmosphere_intermediate.bin', pchem_species_dict)
    #test_whats_going_on('atmosphere_intermediate_aeroscale0.1_radius0.1um.bin', pchem_species_dict)
    #data = load_atmosphere_file('atmosphere_intermediate_aeroscale0.1_radius0.1um_Tmin140.txt')
    data = load_atmosphere_file('atmosphere_intermediate_aeroscale0.1_radius0.1um_constz_eartht.txt')
    plt.plot(data["temp"],data["press"])
    plt.gca().invert_yaxis()
    plt.yscale("log")
    plt.show()

    #zc= make_atmosphere_z_grid_from_yaml('settings.yaml')
    #print(zc)
'''
    from amars_rt import RadiationModelOptions
    options = RadiationModelOptions(
        ncol=1,
        nlyr=80,
        nstr = 4,
        grav=3.711,  # Gravitational acceleration on Mars
        mean_mol_weight=0.044,  # Mean molecular weight of CO2 (kg/mol)
        cp=844,  # Specific heat capacity of CO2 (J/(kg K))
        aerosol_scale_factor = 0.1,  # Aerosol scaling factor
        cSurf=200000,  # Surface thermal inertia (J/(m^2 K))
        kappa=2.0e-2,  # Thermal diffusivity (m^2/s)
        surf_sw_albedo = 0.3,
        sr_sun = 2.92842e-5,
        btemp0 = 240,
        ttemp0 = 140,
        solar_temp = 5772,
        lum_scale = 0.7/4, #adjust by 0.7 for age of the sun, and 1/4 for global average
        nspecies = 5,
        coszen = 1,
        nswbin = 200 
    )
'''
    #update_photochem_alt_only('atmosphere_init_stable.txt', 'settings.yaml', 5, 200, 100, options)
