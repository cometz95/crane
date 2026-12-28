import ast
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch
    from photochem_utils import load_atmosphere_file, modify_atmospheric_parameters, update_photochem_all
except ImportError:
    update_photochem_all = None


ROOT = Path(__file__).resolve().parents[1]


class HandoffSourceTests(unittest.TestCase):
    def test_post_chemistry_starts_new_dilution_and_saves_trace_state(self):
        source = ast.parse((ROOT / "amars.py").read_text())
        assignments = [
            node for node in ast.walk(source)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "do_convective_adjustment"
        ]
        post = next(node for node in assignments if "post_precip_rates" in ast.unparse(node.targets[0]))
        self.assertIsNone(ast.literal_eval(post.value.args[-3]))
        writes = [
            node for node in ast.walk(source)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "update_photochem_all"
        ]
        (write,) = writes
        self.assertGreater(write.lineno, post.lineno)
        self.assertEqual(write.args[6].id, "post_pressure_dilution_factor")


@unittest.skipIf(update_photochem_all is None, "AMARS photochemistry dependencies are not installed")
class PhotochemHandoffTests(unittest.TestCase):
    def test_post_chemistry_dilution_survives_profile_reload(self):
        profile = {
            "alt": [1.0, 2.0], "press": [1.0, 0.8], "temp": [200.0, 200.0],
            "den": [3.62e19, 2.9e19], "CO2": [0.99, 0.99], "OH": [1e-5, 1e-5],
        }
        atm = {
            "alt": torch.tensor([[1000.0, 2000.0]]),
            "temp": torch.tensor([[200.0, 200.0]]),
            "pres": torch.tensor([[50000.0, 80000.0]]),
            "xCO2": torch.tensor([[0.98, 0.99]]),
        }
        trace = {key: torch.tensor(profile[key]).unsqueeze(0) for key in ("CO2", "OH")}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "atmosphere.txt"
            modify_atmospheric_parameters(profile, {}, path)
            update_photochem_all(
                path, atm, trace, None, None, None, torch.tensor([[2.0, 1.0]]),
                ["CO2"], ["xCO2"],
            )
            reloaded = load_atmosphere_file(path)
            np.testing.assert_allclose(reloaded["OH"], [2e-5, 1e-5])
            np.testing.assert_allclose(reloaded["CO2"], [0.98, 0.99])
            restarted_trace = {
                key: torch.tensor(reloaded[key]).unsqueeze(0) for key in ("CO2", "OH")
            }
            update_photochem_all(
                path, atm, restarted_trace, None, None, None, torch.ones_like(atm["pres"]),
                ["CO2"], ["xCO2"],
            )
            np.testing.assert_allclose(load_atmosphere_file(path)["OH"], [2e-5, 1e-5])


if __name__ == "__main__":
    unittest.main()
