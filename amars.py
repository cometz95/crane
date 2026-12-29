import shutil
import copy
import torch
import os
import argparse
import glob
import math

from amars_rt import calc_amars_rt, calc_dTdt
from crane_functions import (
    PhotochemForecast,
    add_latent_energy_diagnostics,
    add_surface_energy_diagnostics,
    bulk_condensation_step_limits,
    calc_cp,
    calc_cp_list,
    calc_dyn_tempstep,
    calc_energy_balance,
    calc_surface_balance_pre_pchem,
    calc_surface_fluxes,
    check_and_rebin_startfile,
    clear_step_outputs,
    config_amars_rt_init,
    do_convective_adjustment,
    get_aero_densities,
    get_aero_species_dry_vdeps,
    get_condensate_bc_types,
    get_restart_state,
    init_from_file,
    init_main_nc,
    load_particle_info,
    merge_ncs,
    pay_photochem_energy_bill,
    restore_output_checkpoint_to_photochem,
    safe_euler_integrate_mixing_ratio,
    safe_euler_integrate_temperature,
    write_step_nc,
)
from photochem_utils import (
    calc_dxdt,
    calc_zlevels_from_file,
    clear_bulk_particle_from_initial_state,
    init_photochem_profiles,
    interp_pl_to_atm_grid,
    run_photochem_onestep_andplot,
    update_p_dens,
    update_photochem_all,
)
from crane_yaml_loader import initialize_from_config

torch.set_default_dtype(torch.float64)

PRINT_ENERGY_LEDGER = False


def choose_main_condensate(
    atm,
    bulk_condensate_key,
    bulk_properties,
    condensate_harp_key,
    condensate_properties,
    water_properties,
):
    """Choose the condensate used for the moist convective lapse rate."""
    if bulk_condensate_key:
        return "x" + bulk_condensate_key, bulk_properties

    water_column = (atm["xH2O"][0] * atm["pres"][0]).sum().item()
    condensate_column = (
        atm[condensate_harp_key][0] * atm["pres"][0]
    ).sum().item()
    if water_column > condensate_column:
        return "xH2O", water_properties
    return condensate_harp_key, condensate_properties


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('yaml_file', type=str)
    args = parser.parse_args()

    params = initialize_from_config(args.yaml_file)
    rundir = ''
    case_name = params['case_name']
    options = params['options']
    load_from_checkpoint = params['load_from_checkpoint']
    upper_relaxation_layers = params["upper_relaxation_layers"]
    upper_relaxation_factor = params["upper_relaxation_factor"]
    photochem_every_steps = params["photochem_every_steps"]
    chemistry_forecast = None
    if photochem_every_steps > 1:
        chemistry_forecast = PhotochemForecast(photochem_every_steps, params["photochem_forecast_max_seconds"])

    #surface pressures of gasses must be modified directly in settings.yaml, essentially choosing their surface inventories
    photo_settings_yaml_filename = os.path.join(rundir, params['photo_settings_yaml_filename'])
    rt_settings_yaml_filename = os.path.join(rundir, params['rt_settings_yaml_filename'])
    photochem_rxn_file = os.path.join(rundir, params['photochem_rxn_file'])

    shared = {}
    outdir_name = os.path.join(rundir, params['outdir_name'])
    outdir_name = os.path.abspath(outdir_name)
    if not os.path.exists(outdir_name):
        os.makedirs(outdir_name)
    elif load_from_checkpoint:
        pass
    else: 
        files = glob.glob(os.path.join(outdir_name, '*'))
        for f in files:
            os.remove(f)

    #for now, make the timesteps all equal
    # otherwise, the code is setup so that dt_rad and dt_photo must be multiples of dt_dyn
    dt_dyn = params['dt_dyn_init']      #seconds
    t_lim = params['t_lim']    #length of time to run the model for, in seconds
    condensate_properties = params['condensate_properties']
    condensate_harp_key = params['condensate_harp_key']
    cond_pchem_name = condensate_harp_key[1:]

    aerosols_list = [species for species in params['pchem_species_dict'] if species.endswith("aer")]
    aero_condensed_densities = get_aero_densities(aerosols_list, photochem_rxn_file)
    aero_species_dry_vdeps = get_aero_species_dry_vdeps(aerosols_list, photo_settings_yaml_filename)

    #io file names
    photo_init_filename = os.path.join(rundir, 'atmosphere_init' + f'_{case_name}' + '.txt')
    #photo_init_filename = 'atmosphere_init_stable.txt'
    intermediate_filename = os.path.join(params['rundir'], 'atmosphere_intermediate' + f'_{case_name}')
    photo_intermediate_filename = os.path.join(rundir, intermediate_filename + '.txt')
    photo_binary_filename = os.path.join(rundir, intermediate_filename + '.bin')
    final_photo_state_filename = os.path.join(rundir, f'atmosphere_final_{case_name}.txt')

    #here we either create a new start file or use an existing one
    restart_surface_ice_reservoirs = {}
    water_condensate_properties = load_particle_info("H2Oaer", photochem_rxn_file)
    if params['gen_new_init_atm']:
        if load_from_checkpoint:
            raise RuntimeError("load_from_checkpoint and gen_new_init_atm should not be used together, you should be using a startfile in the case of load_from_checkpoint")
        z_levels_km = init_photochem_profiles(photo_init_filename, photo_settings_yaml_filename, params['lower_init_lapserate'], params['upper_init_lapserate'], params['Tsurf_init'], params['Tmin_upper'], options, params['keys_to_init'], water_condensate_properties, params['aero_new_radius'], params['kzz'], params['default_aero_radius'], params['H2mr'], photochem_rxn_file)
        shutil.copy(photo_init_filename, photo_intermediate_filename)
    else:
        photo_init_filename = params['pchem_start_file']
        if load_from_checkpoint:
            if not os.path.exists(photo_intermediate_filename):
                raise RuntimeError(f"attempted to load_from_checkpoint, but photo_intermediate_filename ({photo_intermediate_filename}) not found")
            if not (
                os.path.exists(params["out_filename"])
                or glob.glob(os.path.join(params["outdir_name"], "*.nc"))
            ):
                raise RuntimeError(
                    "checkpoint restart requires either the averaged output "
                    f"{params['out_filename']} or individual step files in "
                    f"{params['outdir_name']}"
                )
            check_and_rebin_startfile(photo_intermediate_filename, photo_settings_yaml_filename)
            (
                step,
                tot_time,
                options.btemp0,
                restart_surface_ice_reservoirs,
                restart_output_filename,
            ) = get_restart_state(params)
            restore_output_checkpoint_to_photochem(
                restart_output_filename,
                photo_intermediate_filename,
                params["pchem_species_dict"],
                params["harp_species_dict"],
            )
            clear_step_outputs(params["outdir_name"])
            if os.path.abspath(restart_output_filename) != os.path.abspath(
                params["out_filename"]
            ):
                step = 0
            z_levels_km = calc_zlevels_from_file(photo_intermediate_filename)
        else:
            shutil.copy(photo_init_filename, photo_intermediate_filename)
            check_and_rebin_startfile(photo_intermediate_filename, photo_settings_yaml_filename)
            z_levels_km = calc_zlevels_from_file(photo_init_filename)

    #then we do some stuff to load in the files and initialize the RT and photochem models
    temp, pres, xfrac, atm, x_atm_all, species_ids = init_from_file(photo_intermediate_filename, options, z_levels_km, condensate_harp_key, params['pchem_species_dict'], params['harp_species_dict'])
    clear_bulk_particle_from_initial_state(
        x_atm_all,
        params["bulk_condensate_key"],
    )
        #the below function can be modified to initialize the dT/dt and dx/dt rates, which can be used, if we want to move in the direction of calling the photochem every N timesteps instead of every 1
    #rad, bc, species_mol_weights = init_rates(x_atm_all, photo_binary_filename, photo_intermediate_filename, atm, options, params['pchem_species_dict'], params['harp_species_dict'], params['dt_dyn_init'], shared, params['do_plot'], photo_settings_yaml_filename, params['species_opacity_files_list'], condensate_harp_key, params['aero_new_radius'], params['CIA_tempgrid'], rt_settings_yaml_filename, photochem_rxn_file, cond_pchem_name, rundir, species_ids, params["cia_opacity_files_list"], params["gen_new_cia_cktables"])
    rad, bc, species_mol_weights = config_amars_rt_init(atm, options, params['species_opacity_files_list'], params['aero_new_radius'], params['CIA_tempgrid'], rt_settings_yaml_filename, params['opacity_dir_name'], species_ids, params["cia_opacity_files_list"], params["gen_new_cia_cktables"])
    if not load_from_checkpoint:
        # Photochem's startup normalization sets a fresh column's pressure and
        # composition. A resumed column already has these from the checkpoint.
        atm, _, _, _ = update_p_dens(
            photo_intermediate_filename,
            photo_settings_yaml_filename,
            atm,
            x_atm_all,
            photochem_rxn_file,
            params['pchem_sun_spectrum_file'],
            params['pchem_species_dict'],
            params['harp_species_dict'],
            params["bulk_condensate_key"],
        )
    
    bulk_condensate_key = params["bulk_condensate_key"]
    cp_model_list = calc_cp_list(
        params['pchem_species_dict'], photochem_rxn_file, species_mol_weights, bulk_condensate_key,
    )
    bulk_harp_key = "x" + bulk_condensate_key if bulk_condensate_key else None
    bulk_properties = cp_model_list[-1] if bulk_condensate_key else None
    condensates = {bulk_harp_key: bulk_properties} if bulk_harp_key else {}
    condensates.setdefault("xH2O", water_condensate_properties)
    condensates.setdefault(condensate_harp_key, condensate_properties)
    all_harp_condensate_keys = tuple(condensates)
    all_condensate_properties_list = tuple(condensates.values())
    condensate_bc_types = get_condensate_bc_types(photo_settings_yaml_filename, all_harp_condensate_keys)
    pressure_boundary_condensates = [
        key.removeprefix("x")
        for key, boundary_type in zip(all_harp_condensate_keys, condensate_bc_types)
        if boundary_type == "press" and key != bulk_harp_key
    ]
    if load_from_checkpoint:
        missing_ice_keys = [
            key
            for key in all_harp_condensate_keys
            if key not in restart_surface_ice_reservoirs
        ]
        if missing_ice_keys:
            missing_variables = [
                f"surf_ice_{key[1:]}" for key in missing_ice_keys
            ]
            raise RuntimeError(
                "Restart file is missing required surface-ice variables: "
                f"{missing_variables}"
            )
        surface_ice_reservoirs = {
            key: restart_surface_ice_reservoirs[key]
            for key in all_harp_condensate_keys
        }
    else:
        surface_ice_reservoirs = {
            key: 0.0 for key in all_harp_condensate_keys
        }

    switch_index = 0

    #fresh start (no checkpoint)
    if not load_from_checkpoint:
        init_main_nc(params["out_filename"], atm, bc, all_harp_condensate_keys, aerosols_list)
        tot_time = 0.0
        step = 0

    if params.get('do_switching_pchem_bc'):
        # Determine how many switch points exist
        num_switches = len(params['times_to_switch'])
    
        # Loop until we find the point where tot_time is no longer 
        # past the current switch threshold
        while switch_index < num_switches and tot_time > params['times_to_switch'][switch_index]:
            switch_index += 1
    
        # Grab the filename associated with this index
        if switch_index >= len(params['photo_settings_yaml_filenames']):
            switch_index = len(params['photo_settings_yaml_filenames']) - 1
        photo_settings_yaml_filename = params['photo_settings_yaml_filenames'][switch_index]

    bulk_mass_error = params["bulk_condensation_mass_error_kg_m2"]
    use_bulk_step_limits = bulk_harp_key is not None and math.isfinite(bulk_mass_error)
    previous_fallout = previous_dt = convective_rate = None
    frost_limited_steps = fallout_limited_steps = 0
    while tot_time < t_lim:

        # Each timestep applies radiation, saturation/convective adjustment,
        # chemistry, and a final adjustment for supersaturation made by chemistry.
        netflux, downward_flux, upward_flux = calc_amars_rt(rad, atm, bc, options, condensate_harp_key, params['harp_species_dict'])

        pressure_dilution_factor = None
        main_condensate_key, main_condensate_properties = (
            choose_main_condensate(
                atm,
                params["bulk_condensate_key"],
                bulk_properties,
                condensate_harp_key,
                condensate_properties,
                water_condensate_properties,
            )
        )

        # Use the current atmospheric cp for the temperature-limited timestep.
        options.cp, options.mean_mol_weight = calc_cp(
            cp_model_list,
            atm,
            species_mol_weights,
            params['harp_species_dict'],
            params["bulk_condensate_key"],
            main_condensate_key,
        )
        dTdt_atm, dTdt_surf, surf_forcing = calc_dTdt(
            netflux,
            downward_flux,
            atm,
            bc,
            options,
            shared,
            options.cSurf_dry,
        )
        if upper_relaxation_layers and upper_relaxation_factor > 1:
            # Slow the upper-layer response before selecting the dynamics step.
            dTdt_atm[..., -upper_relaxation_layers:] /= upper_relaxation_factor
        dt_dyn = calc_dyn_tempstep(
            bc["btemp"],
            dTdt_surf,
            atm["temp"],
            dTdt_atm,
            params['dyn_timestep_safety_factor'],
            params['Tmin'],
            params['Tmax'],
        )
        dt_dyn = min(dt_dyn, params["max_dyn_timestep_seconds"], t_lim - tot_time)
        if chemistry_forecast is not None:
            dt_dyn = min(dt_dyn, chemistry_forecast.timestep_limit(photo_settings_yaml_filename))
        if use_bulk_step_limits:
            # Carry the measured convective sensible heating forward as a predictor.
            cooling_tendency = dTdt_atm if convective_rate is None else dTdt_atm + convective_rate
            frost_dt, fallout_dt, previous_fallout = bulk_condensation_step_limits(
                atm, options, bulk_harp_key, bulk_properties.saturation_data,
                cooling_tendency, dt_dyn, params["Tmin"], bulk_mass_error,
                previous_fallout, previous_dt,
            )
            bulk_dt = min(frost_dt, fallout_dt)
            if bulk_dt < dt_dyn:
                frost_limited_steps += int(frost_dt <= fallout_dt)
                fallout_limited_steps += int(fallout_dt < frost_dt)
                dt_dyn = min(dt_dyn, max(0.01, bulk_dt))
        atm_before_rad_heating = copy.deepcopy(atm)
        surface_temp_before_step = bc["btemp"].clone()
        atm, bc, radiative_temperature_diagnostics = safe_euler_integrate_temperature(
            dTdt_atm, dTdt_surf, atm, bc, dt_dyn, options,
            params['dyn_T_cutoff'], params['Tmin'], params['Tmax']
        )
        atm["pres"] = (atm_before_rad_heating["pres"]/atm_before_rad_heating["temp"]) * atm["temp"]
        if use_bulk_step_limits:
            temperature_after_radiation = atm["temp"].clone()
        
        (
            atm,
            precip_rates,
            amd_layers,
            dTdt_latent,
            rh_condensates,
            pressure_dilution_factor,
            _,
            latent_energy_diagnostics,
        ) = do_convective_adjustment(
            atm,
            options,
            all_condensate_properties_list,
            dt_dyn,
            all_harp_condensate_keys,
            dTdt_atm,
            params["rh_condensation"],
            params['Tmin'],
            params['Tmax'],
            params["bulk_condensate_key"],
            params["pchem_k_cond"],
            params["pchem_smooth_factor"],
            params["kzz"],
            main_condensate_key,
            main_condensate_properties,
            atm_before_rad_heating,
            params['harp_species_dict'],
            pressure_dilution_factor,
            cp_model_list,
            species_mol_weights,
        )
        
        surface_ice_reservoirs_before = surface_ice_reservoirs.copy()
        (
            surface_ice_reservoirs_new,
            _,
            pressure_dilution_factor,
            dTdt_surf,
            surface_energy_diagnostics,
        ) = calc_surface_balance_pre_pchem(
            surf_forcing,
            atm,
            bc,
            options.cSurf_dry,
            dt_dyn,
            all_harp_condensate_keys,
            all_condensate_properties_list,
            precip_rates,
            params["bulk_condensate_key"],
            condensate_bc_types,
            surface_ice_reservoirs,
            options,
            params['Tmin'],
            params['Tmax'],
            params['harp_species_dict'],
            pressure_dilution_factor,
        )
        surface_ice_reservoirs = surface_ice_reservoirs_new

        initial_boundary_exchange = dict.fromkeys(pressure_boundary_condensates, 0.0)
        chemistry_inputs = dict(
            x_atm_all=x_atm_all,
            options=options,
            photo_binary_filename=photo_binary_filename,
            photo_intermediate_filename=photo_intermediate_filename,
            atm=atm,
            dt_photo=dt_dyn,
            do_plot=params["do_plot"],
            photo_settings_yaml_filename=photo_settings_yaml_filename,
            photochem_rxn_file=photochem_rxn_file,
            cond_pchem_name=cond_pchem_name,
            pchem_sun_spectrum_file=params["pchem_sun_spectrum_file"],
            pchem_k_cond=params["pchem_k_cond"],
            pchem_k_evap=params["pchem_k_evap"],
            pchem_smooth_factor=params["pchem_smooth_factor"],
            pressure_dilution_factor=pressure_dilution_factor,
            photo_keys=params["pchem_species_dict"],
            harp_keys=params["harp_species_dict"],
            amars_condensate_keys=all_harp_condensate_keys,
            bulk_condensate_key=params["bulk_condensate_key"],
            photochem_threads=params["photochem_threads"],
            initial_boundary_exchange=initial_boundary_exchange,
        )
        if chemistry_forecast is None:
            photo_alt_grid, cond_loss, cond_production, photo_dens, atm, surface_fluxes = (
                run_photochem_onestep_andplot(**chemistry_inputs)
            )
            dxdt_dict = calc_dxdt(photo_dens, photo_binary_filename, photo_intermediate_filename, dt_dyn)
            x_atm_all, atm = safe_euler_integrate_mixing_ratio(
                dxdt_dict, atm, dt_dyn, params["pchem_species_dict"],
                params["harp_species_dict"], x_atm_all, photo_alt_grid,
            )
        else:
            photo_alt_grid, cond_loss, cond_production, _, atm, surface_fluxes = (
                chemistry_forecast.step(chemistry_inputs, t_lim - tot_time)
            )
        (
            energy_from_evap_press_species,
            photochem_surface_clamp_energy,
            photochem_vapor_phase_energy_change,
        ) = pay_photochem_energy_bill(
            surface_fluxes,
            dt_dyn,
            bc,
            options.cSurf_dry,
            all_harp_condensate_keys,
            all_condensate_properties_list,
            condensate_bc_types,
            params['Tmin'],
            params['Tmax'],
            params["bulk_condensate_key"],
            initial_boundary_exchange=initial_boundary_exchange,
        )
        surface_energy_diagnostics["clamp_energy"] = (
            surface_energy_diagnostics["clamp_energy"]
            + photochem_surface_clamp_energy
        )

        # Chemistry can create supersaturation. Re-equilibrate the column before
        # saving it, while keeping this pass's precipitation and energy separate.
        main_condensate_key, main_condensate_properties = (
            choose_main_condensate(
                atm,
                params["bulk_condensate_key"],
                bulk_properties,
                condensate_harp_key,
                condensate_properties,
                water_condensate_properties,
            )
        )
        options.cp, options.mean_mol_weight = calc_cp(
            cp_model_list,
            atm,
            species_mol_weights,
            params["harp_species_dict"],
            params["bulk_condensate_key"],
            main_condensate_key,
        )
        atm_before_post_adjustment = copy.deepcopy(atm)
        (
            atm,
            post_precip_rates,
            post_amd_layers,
            post_dTdt_latent,
            rh_condensates,
            post_pressure_dilution_factor,
            _,
            post_latent_energy,
        ) = do_convective_adjustment(
            atm,
            options,
            all_condensate_properties_list,
            dt_dyn,
            all_harp_condensate_keys,
            torch.zeros_like(dTdt_atm),
            params["rh_condensation"],
            params["Tmin"],
            params["Tmax"],
            params["bulk_condensate_key"],
            params["pchem_k_cond"],
            params["pchem_smooth_factor"],
            params["kzz"],
            main_condensate_key,
            main_condensate_properties,
            atm_before_post_adjustment,
            params["harp_species_dict"],
            None,  # Photochem already applied the pre-chemistry dilution.
            cp_model_list,
            species_mol_weights,
        )
        add_latent_energy_diagnostics(
            latent_energy_diagnostics,
            post_latent_energy,
        )
        dTdt_latent += post_dTdt_latent
        precip_rates = [
            first + second
            for first, second in zip(precip_rates, post_precip_rates)
        ]
        amd_layers = [
            first + second
            for first, second in zip(amd_layers, post_amd_layers)
        ]

        zero_surface_forcing = torch.zeros_like(surf_forcing)
        (
            surface_ice_reservoirs,
            _,
            post_pressure_dilution_factor,
            _,
            post_surface_energy,
        ) = calc_surface_balance_pre_pchem(
            zero_surface_forcing,
            atm,
            bc,
            options.cSurf_dry,
            dt_dyn,
            all_harp_condensate_keys,
            all_condensate_properties_list,
            post_precip_rates,
            params["bulk_condensate_key"],
            condensate_bc_types,
            surface_ice_reservoirs,
            options,
            params["Tmin"],
            params["Tmax"],
            params["harp_species_dict"],
            post_pressure_dilution_factor,
        )
        add_surface_energy_diagnostics(
            surface_energy_diagnostics,
            post_surface_energy,
        )
        if use_bulk_step_limits:
            convective_rate = (atm["temp"] - temperature_after_radiation) / dt_dyn - dTdt_latent
            previous_dt = dt_dyn

        surface_ice_change = {
            key: surface_ice_reservoirs[key]
            - surface_ice_reservoirs_before[key]
            for key in all_harp_condensate_keys
        }
        
        # Diagnose radiative, sensible, latent-transfer, and surface-ice storage.
        energy_residual, energy_diagnostics = calc_energy_balance(
            netflux,
            dTdt_latent,
            atm,
            options,
            options.cSurf_dry,
            surface_ice_change,
            all_harp_condensate_keys,
            all_condensate_properties_list,
            dt_dyn,
            bc["btemp"],
            energy_from_evap_press_species,
            latent_energy_diagnostics,
            surface_energy_diagnostics,
            surf_forcing,
            surface_temp_before_step,
            radiative_temperature_diagnostics,
            photochem_vapor_phase_energy_change,
            print_ledger=PRINT_ENERGY_LEDGER,
        )

        cond_loss, cond_production = interp_pl_to_atm_grid(atm['alt'], photo_alt_grid, cond_loss, cond_production)
        cond_net = ((cond_production - cond_loss) * atm['dz'].detach().cpu().numpy()).sum()
        surface_fluxes = calc_surface_fluxes(atm, photo_intermediate_filename, options.grav, options.mean_mol_weight, aerosols_list, aero_condensed_densities, aero_species_dry_vdeps)

        # Store corrected trace species with the state used for restart.
        if torch.any(post_pressure_dilution_factor != 1.0):
            update_photochem_all(
                photo_intermediate_filename,
                atm,
                x_atm_all,
                photo_settings_yaml_filename,
                photochem_rxn_file,
                params["pchem_sun_spectrum_file"],
                post_pressure_dilution_factor,
                params["pchem_species_dict"],
                params["harp_species_dict"],
            )

        # Report relative humidity for the final state saved this timestep.
        rh_condensates = [
            (atm[key] * atm["pres"])
            / properties.saturation_data.sat_pressure(atm["temp"])
            for key, properties in zip(
                all_harp_condensate_keys,
                all_condensate_properties_list,
            )
        ]
        
        tot_time += dt_dyn
        step += 1
        step_nc_file = os.path.join(outdir_name, f"output_{case_name}_{step}.nc")
        write_step_nc(
            step_nc_file,
            tot_time,
            atm,
            bc,
            precip_rates,
            cond_net,
            surface_fluxes,
            all_harp_condensate_keys,
            dt_dyn,
            rh_condensates,
            surface_ice_reservoirs,
        )

        if step % params['merge_step'] == 0:
            merge_ncs(
                main_nc=params["out_filename"],
                outdir=outdir_name,
                end_step=step,
                merge_step=params["merge_step"],
            )


        if params['do_switching_pchem_bc']:
            if switch_index < len(params['times_to_switch']) and tot_time > params['times_to_switch'][switch_index]:
                switch_index += 1
                if switch_index < len(params['photo_settings_yaml_filenames']):
                    photo_settings_yaml_filename = params['photo_settings_yaml_filenames'][switch_index]
        
        #print(step)

    if use_bulk_step_limits:
        print(f"Bulk condensation timestep limited {frost_limited_steps} steps on frost onset "
              f"and {fallout_limited_steps} steps on fallout rate changes")
    print('model finished successfully after ' + str(tot_time) + ' seconds')
    shutil.copy(photo_intermediate_filename, final_photo_state_filename)
