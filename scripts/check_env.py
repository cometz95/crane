#!/usr/bin/env python3
"""Check the scientific runtime and imports required by AMARS."""
import argparse
from importlib import import_module, metadata
import json
from pathlib import Path
import sys


REQUIRED = {
    "photochem": "0.9.3",
    "photochem_clima_data": "0.3.4",
    "torch": "2.7.1+cpu",
    "pydisort": "1.3.3",
    "pyharp": "1.7.6",
}
MODULES = [
    "numpy", "scipy", "pandas", "xarray", "netCDF4", "h5py", "yaml",
    "ruamel.yaml", "matplotlib", "threadpoolctl", "photochem", "pyharp",
]


def check():
    errors = []
    versions = {}
    if sys.version_info[:2] != (3, 13):
        errors.append(f"Python 3.13 is required; running {sys.version.split()[0]}")
    for name, expected in REQUIRED.items():
        try:
            actual = metadata.version(name)
            versions[name] = actual
            if actual != expected:
                errors.append(f"{name}: expected {expected}, found {actual}")
        except metadata.PackageNotFoundError:
            errors.append(f"{name}: not installed")
    for name in MODULES:
        try:
            import_module(name)
        except Exception as exc:
            errors.append(f"import {name}: {type(exc).__name__}: {exc}")
    if not errors:
        try:
            from photochem.utils import check_thermo_continuity, make_thermo_continuous
            import torch
            torch.set_num_threads(1)
            if torch.ones(2).sum().item() != 2:
                raise RuntimeError("PyTorch CPU calculation failed")
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            for name in ("amars_rt", "photochem_utils", "crane_functions", "crane_yaml_loader"):
                import_module(name)
        except Exception as exc:
            errors.append(f"AMARS runtime: {type(exc).__name__}: {exc}")
    if errors:
        raise RuntimeError("\n".join(errors))
    return {"python": sys.version.split()[0], "executable": sys.executable, **versions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    try:
        versions = check()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not args.quiet:
        print(json.dumps(versions, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
