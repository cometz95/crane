"""Generate the AMARS case grid used for the Great Lakes Jan31 experiments."""

import argparse
from copy import deepcopy
from itertools import product
import math
from pathlib import Path
import shutil

import yaml


SETUP_DIR = Path(__file__).resolve().parent
TEMPLATE = SETUP_DIR / "crane_config_v2.yaml"
BUNDLED_PROFILES = SETUP_DIR / "starting_profiles"
CO2_PRESSURES = (5e5, 1e6, 1.5e6)  # dyn/cm²
H2_ON_PRESSURES = {5e5: 105000.0, 1e6: 47625.0, 1.5e6: 28845.0}
FLUX_GASES = ("SO2", "H2S")
DEFAULT_FLUXES = (2e8, 2e10, 2e12, 2e14, 2e16)  # molecules/cm²/s
ERUPTION_SHUTOFF_SECONDS = {2e16: 315400000, 2e15: 3154000000}
STARTING_STATES = {
    (5e5, "on"): (261.1398972530006, 109),
    (5e5, "off"): (219.725057925529, 110),
    (1e6, "on"): (261.0972250843554, 111),
    (1e6, "off"): (222.99531236027772, 112),
    (1.5e6, "on"): (261.1503309305651, 113),
    (1.5e6, "off"): (225.5181172516557, 114),
}


def pressure_label(value):
    return f"{value:.0e}".replace("+0", "").replace("+", "")


def required_file(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required AMARS input is missing: {path}")
    return path


def starting_profile(profiles, co2, h2):
    _, case_number = STARTING_STATES[co2, h2]
    name = f"case{case_number}_CO2_{pressure_label(co2)}_SO2_2e0_aero_0.1um_H2_{h2}_scale_1.0"
    return profiles / name / f"atmosphere_intermediate_{name}.txt"


def radiation_config(template, input_dir, runtime_inputs, runtime_case):
    radiation = deepcopy(template)
    for name, entry in radiation["opacities"].items():
        if "data" not in entry:
            continue
        paths = []
        bands = [band for band in radiation["bands"] if name in radiation[band]["opacities"]]
        for data_name in entry["data"]:
            filename = Path(data_name).name
            if filename.endswith(".pt"):
                # AMARS writes these compiled opacities for the case at startup.
                paths.append(str(runtime_case / filename))
            else:
                for band in bands:
                    required_file(input_dir / filename.replace("<band>", band))
                paths.append(str(runtime_inputs / filename))
        entry["data"] = paths
    return radiation


def generate_cases(args):
    inputs = args.input_dir.resolve()
    profiles = (args.profiles_dir or inputs).resolve()
    if args.profiles_dir is None and not any(
        starting_profile(inputs, co2, h2).is_file() for co2, h2 in STARTING_STATES
    ):
        profiles = BUNDLED_PROFILES
    output = args.output_dir.resolve()
    runtime_inputs = (args.node_input_dir or inputs).resolve()
    node_jobs = args.node_jobs_root.resolve() if args.node_jobs_root else None
    fluxes = args.flux or DEFAULT_FLUXES
    radii = args.radius_um or (0.1,)
    template = yaml.safe_load(required_file(args.template).read_text())
    settings = required_file(inputs / "settings.yaml")
    radiation_templates = {
        gas: yaml.safe_load(required_file(inputs / f"amars-ck_{gas}.yaml").read_text())
        for gas in FLUX_GASES
    }
    for name in ("zahnle_amars.yaml", "Sun_3.5Ga.txt", "CO2-CO2_2018.cia", "CO2-H2_2018.cia"):
        required_file(inputs / name)

    cases = []
    for number, (co2, gas, flux, radius, h2) in enumerate(
        product(CO2_PRESSURES, FLUX_GASES, fluxes, radii, ("on", "off")), start=1
    ):
        co2_label = pressure_label(co2)
        case_id = f"{number}_CO2_{co2_label}_{gas}_{pressure_label(flux)}_aero_{radius:g}um_H2_{h2}_scale_1.0"
        case_dir = output / f"case{case_id}"
        if case_dir.exists() or case_dir.is_symlink():
            raise FileExistsError(f"Case directory already exists: {case_dir}")
        runtime_case = node_jobs / f"case_{number}" if node_jobs else case_dir
        temperature, _ = STARTING_STATES[co2, h2]
        profile = required_file(starting_profile(profiles, co2, h2))
        # Crane indexes opacity files by the position of the corresponding species.
        species_opacities = {
            "CO2": "",
            "H2O": "",
            gas: "",
            "H2": "",
            "S8aer": f"s8_mieparams_r{radius:g}um.txt",
            "H2SO4aer": f"h2so4_mieparams_r{radius:g}um.txt",
        }
        for name in species_opacities.values():
            if name:
                required_file(inputs / name)

        cfg = deepcopy(template)
        cfg["case_name"] = case_dir.name
        cfg["radiation_options"].update(
            btemp0=temperature, pbot=(co2 + H2_ON_PRESSURES[co2]) / 1e6,
            aerosol_scale_factors=[1.0, 1.0],
        )
        cfg["atmosphere_settings"].update(
            aero_new_radius=radius * 1e-4, gen_new_init_atm=False, pchem_start_file=str(profile),
        )
        cfg["photochem_surface_pressures"].update(
            CO2=co2, H2=H2_ON_PRESSURES[co2] if h2 == "on" else args.h2_off_pa * 10,
        )
        cfg["photochem_surface_fluxes"] = {"SO2": "2.0e0", "H2S": "2.0e0", gas: f"{flux:.1e}"}
        cfg["species"].update(
            pchem_species=list(species_opacities),
            harp_species=[f"x{name}" for name in species_opacities],
            condensate_harp_key=f"x{gas}", condensate_name=f"{gas}aer",
        )
        cfg["runtime"].update(
            rundir=str(runtime_case), outdir_name=str(runtime_case / "outputs"),
            opacity_dir_name=str(runtime_case), running_batches_from_template=False,
            load_from_checkpoint=False,
        )
        cfg["filenames"].update(
            photo_settings_yaml=str(runtime_case / "settings.yaml"),
            rt_settings_yaml=str(runtime_case / f"amars-ck_{gas}.yaml"),
            photochem_rxn_file=str(runtime_inputs / "zahnle_amars.yaml"),
            pchem_sun_spectrum_file=str(runtime_inputs / "Sun_3.5Ga.txt"),
            species_opacity_files_list=[
                str(runtime_inputs / name) if name else "" for name in species_opacities.values()
            ],
            cia_opacity_files_list=[str(runtime_inputs / name) for name in ("CO2-CO2_2018.cia", "CO2-H2_2018.cia")],
            out_filename=str(runtime_case / "out.nc"),
        )
        cfg["chemical_switching"]["do_switching_pchem_bc"] = False
        if flux in ERUPTION_SHUTOFF_SECONDS:
            cfg["chemical_switching"].update(
                do_switching_pchem_bc=True,
                times_to_switch=[ERUPTION_SHUTOFF_SECONDS[flux], 31540000000],
                photo_settings_yaml_filenames=[str(runtime_case / name) for name in ("settings.yaml", "settings2.yaml")],
            )
        radiation = radiation_config(radiation_templates[gas], inputs, runtime_inputs, runtime_case)
        cases.append((case_dir, case_id, gas, cfg, radiation))

    output.mkdir(parents=True, exist_ok=True)
    for case_dir, case_id, gas, cfg, radiation in cases:
        case_dir.mkdir()
        shutil.copy2(settings, case_dir / "settings.yaml")
        (case_dir / f"amars-ck_{gas}.yaml").write_text(yaml.safe_dump(radiation, sort_keys=False))
        (case_dir / f"config_{case_id}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing the AMARS chemistry and opacity inputs")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for generated cases")
    parser.add_argument(
        "--profiles-dir", type=Path,
        help="Directory containing the six starting-profile case directories. Otherwise use the input directory or the bundled set.",
    )
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--flux", type=float, action="append", help="Replace the default flux grid in molecules/cm²/s. Repeat for more values.")
    parser.add_argument("--radius-um", type=float, action="append", help="Replace the default 0.1 µm aerosol radius. Repeat for more values.")
    parser.add_argument("--h2-off-pa", type=float, default=0.1, help="H₂ boundary pressure for H₂-off cases in Pa")
    parser.add_argument("--node-jobs-root", type=Path, help="Optional compute-node parent of case_1, case_2, etc.")
    parser.add_argument("--node-input-dir", type=Path, help="Optional compute-node directory of staged shared inputs")
    args = parser.parse_args()
    for name, values in (("--flux", args.flux), ("--radius-um", args.radius_um)):
        if any(not math.isfinite(value) or value <= 0 for value in values or ()):
            parser.error(f"{name} must be finite and positive")
    if not math.isfinite(args.h2_off_pa) or args.h2_off_pa < 0:
        parser.error("--h2-off-pa must be finite and nonnegative")
    try:
        print(f"Generated {generate_cases(args)} cases in {args.output_dir.resolve()}")
    except OSError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
