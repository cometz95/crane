from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
    import amars_rt
except ImportError:
    amars_rt = None


@unittest.skipIf(amars_rt is None, "AMARS radiation dependencies are not installed")
class RadiationSpeciesOrderTests(unittest.TestCase):
    def test_permuted_registry_preserves_weights_and_scaled_concentrations(self):
        model_keys = ["xCO2", "xS8aer", "xH2SO4aer"]
        model_ids = {key: i for i, key in enumerate(model_keys)}
        radiation_names = ["S8", "H2SO4", "CO2"]
        radiation_weights = [0.25648, 0.098072, 0.04401]
        options = SimpleNamespace(
            btemp0=180.0, ttemp0=140.0, nspecies=3, aerosol_scale_factors=[2.0, 3.0]
        )
        atm = {
            "alt": torch.zeros((1, 1)),
            "dz": torch.ones(1),
            "temp": torch.full((1, 1), 200.0),
            "pres": torch.full((1, 1), 200.0 * amars_rt.constants.Rgas),
            "xCO2": torch.full((1, 1), 0.8),
            "xS8aer": torch.full((1, 1), 0.01),
            "xH2SO4aer": torch.full((1, 1), 0.02),
        }
        radiation_options = Mock()
        radiation_options.bands.return_value = {}
        solver = Mock()
        solver.forward.return_value = (None, None, None)
        with (
            patch.object(amars_rt, "RadiationOptions") as options_type,
            patch.object(amars_rt.pyharp, "species_names", return_value=radiation_names),
            patch.object(amars_rt.pyharp, "species_weights", return_value=radiation_weights),
            patch.object(amars_rt, "Radiation", return_value=solver),
        ):
            options_type.from_yaml.return_value = radiation_options
            rad, bc, weights = amars_rt.config_amars_rt_init(
                atm, options, [], 0.0, (), "unused.yaml", "", model_ids, [], False
            )

        self.assertEqual(weights, [0.04401, 0.25648, 0.098072])
        amars_rt.calc_amars_rt(rad, atm, bc, options, "xCO2", model_keys)
        concentrations = solver.forward.call_args.args[0]
        torch.testing.assert_close(concentrations, torch.tensor([[[0.02, 0.06, 0.8]]]))

    def test_missing_radiation_species_reports_the_amars_key(self):
        with self.assertRaisesRegex(ValueError, "xH2SO4aer"):
            amars_rt.map_radiation_species({"xH2SO4aer": 0}, ["S8"])


if __name__ == "__main__":
    unittest.main()
