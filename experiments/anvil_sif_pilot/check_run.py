"""Verify the Case 25 checkpoint and report comparable endpoints."""

import argparse
import json
from pathlib import Path

import netCDF4
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("end_seconds", type=float)
    args = parser.parse_args()

    with netCDF4.Dataset(args.checkpoint) as data:
        ages = np.asarray(data["tot_time"][:])
        pressure = np.asarray(data["pres"][:, 0]) * np.asarray(data["xCO2"][:, 0])
        if ages.size < 2 or not np.isclose(ages[-1], args.end_seconds, rtol=0, atol=1e-6):
            raise RuntimeError(f"Expected a checkpoint at {args.end_seconds:g} s in {args.checkpoint}")
        if not (np.isfinite(pressure).all() and (np.diff(ages) > 0).all()):
            raise RuntimeError(f"Invalid checkpoint chronology or pressure in {args.checkpoint}")
        print(json.dumps({
            "seconds_simulated": float(ages[-1]),
            "saved_steps": len(ages) - 1,
            "bottom_CO2_end_pa": float(pressure[-1]),
            "co2_fallout_ice_equivalent_m": float(np.dot(np.diff(ages), data["precip_rate_CO2"][1:])),
            "surface_CO2_ice_end_kg_m2": float(data["surf_ice_CO2"][-1]),
        }))


if __name__ == "__main__":
    main()
