import math
import os
import yaml
from ruamel.yaml import YAML
import shutil

from amars_rt import RadiationModelOptions
from crane_functions import compute_molecules_per_particle, make_radius_dict, load_particle_info
from photochem_utils import prepare_photochem_mechanism

def load_config(yaml_file):
    with open(yaml_file, "r") as f:
        return yaml.safe_load(f)

def optional_positive_runtime_number(runtime, name):
    configured = runtime.get(name)
    if configured is None:
        return math.inf
    try:
        value = float(configured)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"runtime.{name} must be null or a finite positive number") from exc
    if isinstance(configured, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"runtime.{name} must be null or a finite positive number")
    return value

def initialize_from_config(config_path):
    config = load_config(config_path)

    # === Case name ===
    case_name = config["case_name"]

    # === Radiation options ===
    rad = config["radiation_options"]
    options = RadiationModelOptions(**rad)

    # === Temperature profile ===
    atmset = config["atmosphere_settings"]
    Tsurf_init = atmset["Tsurf_init"]
    Tmin_upper = atmset["Tmin_upper"]
    dyn_T_cutoff = atmset["dyn_T_cutoff"]
    kzz = atmset["kzz"]
    default_aero_radius = atmset["default_aero_radius"]
    aero_new_radius = float(atmset["aero_new_radius"])
    particles_with_new_radius = atmset["particles_with_new_radius"]
    upper_init_lapserate = atmset['upper_init_lapserate']
    Tmin = atmset['Tmin']
    Tmax = atmset['Tmax']
    gen_new_init_atm = atmset['gen_new_init_atm']
    pchem_start_file = atmset['pchem_start_file']
    pchem_nlyr = atmset["pchem_nlyr"]
    pchem_k_cond = atmset["pchem_k_cond"]
    pchem_k_evap = atmset["pchem_k_evap"]
    pchem_smooth_factor = atmset["pchem_smooth_factor"]

    condition_1 = gen_new_init_atm and (pchem_start_file == "")
    condition_2 = (not gen_new_init_atm) and (pchem_start_file != "")

    assert condition_1 or condition_2, (
        "when gen_new_init_atm is True, pchem_start_file must be a blank string. when gen_new_init_atm is false, you must provide the startfile for photochem"
    )

    lower_init_lapserate = (options.grav / options.cp) * 1000

    # === CIA temp grid ===
    Tref = config["cia_tempgrid"]["Tref"]
    T_plusminus = config["cia_tempgrid"]["T_plusminus"]
    Tpoints = config["cia_tempgrid"]["Tpoints"]
    CIA_tempgrid = (Tref, T_plusminus, Tpoints)
    gen_new_cia_cktables = config["cia_tempgrid"]["gen_new_cia_cktables"]

    # === File names ===
    files = config["filenames"]
    photo_settings_yaml_filename = files["photo_settings_yaml"]
    rt_settings_yaml_filename = files["rt_settings_yaml"]
    photochem_rxn_file = files["photochem_rxn_file"]
    species_opacity_files_list = files["species_opacity_files_list"]
    pchem_sun_spectrum_file = files["pchem_sun_spectrum_file"]
    cia_opacity_files_list = files["cia_opacity_files_list"]
    out_filename = files["out_filename"]

    # === Runtime settings ===
    runtime = config["runtime"]
    upper_relaxation_layers = runtime.get("upper_relaxation_layers", 0)
    if type(upper_relaxation_layers) is not int or not 0 <= upper_relaxation_layers < options.nlyr:
        raise ValueError("runtime.upper_relaxation_layers must be a nonnegative integer smaller than the grid layer count")
    configured_factor = runtime.get("upper_relaxation_factor", 1.0)
    try:
        upper_relaxation_factor = float(configured_factor)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("runtime.upper_relaxation_factor must be a finite number at least 1") from exc
    if isinstance(configured_factor, bool) or not math.isfinite(upper_relaxation_factor) or upper_relaxation_factor < 1:
        raise ValueError("runtime.upper_relaxation_factor must be a finite number at least 1")
    photochem_threads = runtime.get("photochem_threads", 1)
    if type(photochem_threads) is not int or photochem_threads < 1:
        raise ValueError("runtime.photochem_threads must be a positive integer")
    photochem_every_steps = runtime.get("photochem_every_steps", 1)
    if type(photochem_every_steps) is not int or photochem_every_steps < 1:
        raise ValueError("runtime.photochem_every_steps must be a positive integer")
    photochem_forecast_max_seconds = optional_positive_runtime_number(runtime, "photochem_forecast_max_seconds")
    max_dyn_timestep_seconds = optional_positive_runtime_number(runtime, "max_dyn_timestep_seconds")
    bulk_condensation_mass_error = optional_positive_runtime_number(runtime, "bulk_condensation_mass_error_kg_m2")
    do_plot = runtime["do_plot"]
    outdir_name = runtime["outdir_name"]
    dt_dyn_init = runtime["dt_dyn_init"]
    t_lim = runtime["t_lim"]
    writeout_step = runtime["writeout_step"]
    merge_step = runtime["merge_step"]
    dyn_timestep_safety_factor = runtime["dyn_timestep_safety_factor"]
    rundir = ''
    running_batches_from_template = runtime['running_batches_from_template']
    opacity_dir_name = runtime['opacity_dir_name']
    load_from_checkpoint = runtime['load_from_checkpoint']

    # === Species ===
    species = config["species"]
    pchem_species_dict = species["pchem_species"]
    harp_species_dict = species["harp_species"]
    condensate_harp_key = species["condensate_harp_key"]
    condensate_name = species["condensate_name"]
    bulk_condensate_key = species["bulk_condensate_key"]
    bulk_condensate_lowerbound = None
    if bulk_condensate_key != '':
        bulk_condensate_lowerbound = (
            float(config["photochem_surface_pressures"][bulk_condensate_key]) / 10
        )  # convert dyn cm^-2 to Pa

    # === Chemical switching ===
    chem = config["chemical_switching"]
    do_switching_pchem_bc = chem["do_switching_pchem_bc"]
    times_to_switch = chem["times_to_switch"]
    photo_settings_yaml_filenames = chem["photo_settings_yaml_filenames"]

    keys_to_init = ['CO2', 'H2', 'H2O'] + particles_with_new_radius

    photochem_rxn_file = prepare_photochem_mechanism(photochem_rxn_file, runtime["rundir"], case_name)
    radius_dict = make_radius_dict(photochem_rxn_file, particles_with_new_radius, default_aero_radius, aero_new_radius)
    molec_per_particle_dict = compute_molecules_per_particle(photochem_rxn_file, radius_dict)
    condensate_properties = load_particle_info(condensate_name, photochem_rxn_file)

    update_boundary_conditions(os.path.join(rundir, photo_settings_yaml_filename), config["photochem_surface_pressures"], config["photochem_surface_fluxes"])
    
    rh_condensation = config["species"]["rh_condensation"]
    apply_rh_cond_to_settings(
        rh_condensation,
        os.path.join(rundir, photo_settings_yaml_filename),
        bulk_condensate_key
    )
    
    if running_batches_from_template:
        apply_dir_to_opacities_yaml(opacity_dir_name, os.path.join(rundir, rt_settings_yaml_filename))

    H2mr = float(config["photochem_surface_pressures"]['H2'])/float(config["photochem_surface_pressures"]['CO2'])

    update_pchem_nlyr(os.path.join(rundir, photo_settings_yaml_filename), pchem_nlyr)

    if do_switching_pchem_bc:
        old_file = config["chemical_switching"]["photo_settings_yaml_filenames"][0]
        new_file = config["chemical_switching"]["photo_settings_yaml_filenames"][1]
        shutil.copy2(old_file, new_file)

        for key in config["photochem_surface_fluxes"].keys():
            config["photochem_surface_fluxes"][key] = "1.0e+1"

        update_boundary_conditions(new_file, config["photochem_surface_pressures"], config["photochem_surface_fluxes"])


    return {
        "case_name": case_name,
        "options": options,
        "lower_init_lapserate": lower_init_lapserate,
        "upper_init_lapserate": upper_init_lapserate,
        "Tsurf_init": Tsurf_init,
        "Tmin_upper": Tmin_upper,
        "dyn_T_cutoff": dyn_T_cutoff,
        "kzz": float(kzz),
        "H2mr": H2mr,
        "CIA_tempgrid": CIA_tempgrid,
        "photo_settings_yaml_filename": photo_settings_yaml_filename,
        "rt_settings_yaml_filename": rt_settings_yaml_filename,
        "photochem_rxn_file": photochem_rxn_file,
        "species_opacity_files_list": species_opacity_files_list,
        "do_plot": do_plot,
        "outdir_name": outdir_name,
        "dt_dyn_init": dt_dyn_init,
        "upper_relaxation_layers": upper_relaxation_layers,
        "upper_relaxation_factor": upper_relaxation_factor,
        "photochem_threads": photochem_threads,
        "photochem_every_steps": photochem_every_steps,
        "photochem_forecast_max_seconds": photochem_forecast_max_seconds,
        "max_dyn_timestep_seconds": max_dyn_timestep_seconds,
        "bulk_condensation_mass_error_kg_m2": bulk_condensation_mass_error,
        "t_lim": t_lim,
        "writeout_step": writeout_step,
        "dyn_timestep_safety_factor": dyn_timestep_safety_factor,
        "pchem_species_dict": pchem_species_dict,
        "harp_species_dict": harp_species_dict,
        "aero_new_radius": aero_new_radius,
        "default_aero_radius": default_aero_radius,
        "condensate_harp_key": condensate_harp_key,
        "condensate_properties": condensate_properties,
        "radius_dict": radius_dict,
        "molec_per_particle_dict": molec_per_particle_dict,
        "particles_with_new_radius": particles_with_new_radius,
        "keys_to_init": keys_to_init,
        "do_switching_pchem_bc": do_switching_pchem_bc,
        "times_to_switch": times_to_switch,
        "photo_settings_yaml_filenames": photo_settings_yaml_filenames,
        "rh_condensation": rh_condensation,
        "Tmin": Tmin,
        "Tmax": Tmax,
        "rundir": config["runtime"]["rundir"],
        "gen_new_init_atm": gen_new_init_atm,
        "pchem_start_file": pchem_start_file,
        "pchem_sun_spectrum_file": pchem_sun_spectrum_file,
        "cia_opacity_files_list": cia_opacity_files_list,
        "gen_new_cia_cktables": gen_new_cia_cktables,
        "running_batches_from_template": running_batches_from_template,
        "opacity_dir_name": opacity_dir_name,
        "out_filename": out_filename,
        "merge_step": merge_step,
        "bulk_condensate_key": bulk_condensate_key,
        "pchem_nlyr": pchem_nlyr,
        "load_from_checkpoint": load_from_checkpoint,
        "bulk_condensate_lowerbound": bulk_condensate_lowerbound,
        "pchem_k_cond": pchem_k_cond,
        "pchem_k_evap": pchem_k_evap,
        "pchem_smooth_factor": pchem_smooth_factor
    }

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

def update_boundary_conditions(file_path, pressures, fluxes):
    """
    Update boundary conditions in a YAML file based on given pressures and fluxes.
    """

    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096   # avoid line wrapping

    # Load YAML
    with open(file_path, "r") as file:
        yaml_data = yaml.load(file)

    # Construct updates dict automatically
    updates = {}
    for species, value in pressures.items():
        m = CommentedMap([("type", "press"), ("press", float(value))])
        m.fa.set_flow_style()  # force {inline: dict}
        updates[species] = {"lower-boundary": m}
    for species, value in fluxes.items():
        m = CommentedMap([("type", "flux"), ("flux", float(value))])
        m.fa.set_flow_style()
        updates[species] = {"lower-boundary": m}

    # Apply updates in-place
    for boundary_entry in yaml_data.get("boundary-conditions"):
        species_name = boundary_entry.get("name")
        if species_name in updates:
            for boundary_type, new_values in updates[species_name].items():
                if boundary_entry.get(boundary_type):
                    boundary_entry[boundary_type] = new_values

    # Save updated YAML back
    with open(file_path, "w") as file:
        yaml.dump(yaml_data, file)

def apply_rh_cond_to_settings(rh_cond_val, settings_yaml_path, bulk_condensate_key):
    yaml = YAML()
    yaml.preserve_quotes = True

    with open(settings_yaml_path, "r") as f:
        data = yaml.load(f)

    for entry in data.get("particles", []):
        if entry["name"] == bulk_condensate_key + "aer":
            entry["RH-condensation"] = 1.0
        else:
            entry["RH-condensation"] = rh_cond_val

    with open(settings_yaml_path, "w") as f:
        yaml.dump(data, f)

def apply_dir_to_opacities_yaml(opacity_dir_name, yaml_path):
    """
    Prefixes the opacity_dir_name to .pt files and /tmp/cometz_scripts/ to .nc files
    in the opacities section of the YAML file.
    """
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096  # Prevent linebreaks in long flow style lists

    with open(yaml_path, "r") as f:
        data = yaml.load(f)

    from ruamel.yaml.comments import CommentedSeq
    opacities = data.get("opacities", {})
    
    for opacity_name, opacity_info in opacities.items():
        if "data" in opacity_info and isinstance(opacity_info["data"], list):
            new_data = CommentedSeq()
            for fname in opacity_info["data"]:
                
                # Handle .pt files (Original logic)
                if fname.endswith(".pt"):
                    if not fname.startswith(f"{opacity_dir_name}/"):
                        new_data.append(f"{opacity_dir_name}/" + fname)
                    else:
                        new_data.append(fname)
                        
                # Handle .nc files (New logic)
                elif fname.endswith(".nc"):
                    if not fname.startswith("/tmp/cometz_scripts/"):
                        new_data.append("/tmp/cometz_scripts/" + fname)
                    else:
                        new_data.append(fname)
                        
                # Fallback: if it's neither, append it unchanged
                else:
                    new_data.append(fname)
                    
            new_data.fa.set_flow_style()
            opacity_info["data"] = new_data

    with open(yaml_path, "w") as f:
        yaml.dump(data, f)

def update_pchem_nlyr(settings_yaml_path, pchem_nlyr):
    yaml = YAML()
    yaml.preserve_quotes = True

    with open(settings_yaml_path, "r") as f:
        data = yaml.load(f)

    # Update the number of layers
    if "atmosphere-grid" in data:
        data["atmosphere-grid"]["number-of-layers"] = pchem_nlyr
    else:
        raise KeyError("Key 'atmosphere-grid' not found in YAML file.")

    # Save YAML
    with open(settings_yaml_path, "w") as f:
        yaml.dump(data, f)

    
