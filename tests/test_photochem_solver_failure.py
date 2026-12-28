from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

try:
    import torch
    import photochem_utils
except ImportError:
    photochem_utils = None


@unittest.skipIf(photochem_utils is None, "AMARS photochemistry dependencies are not installed")
class PhotochemSolverFailureTests(unittest.TestCase):
    def test_openmp_limit_is_restored_on_solver_error(self):
        try:
            from threadpoolctl import threadpool_info
        except ImportError:
            self.skipTest("threadpoolctl is not installed")

        def openmp_threads():
            return {
                pool["filepath"]: pool["num_threads"]
                for pool in threadpool_info()
                if pool["user_api"] == "openmp"
            }

        original = openmp_threads()
        if not original:
            self.skipTest("No native OpenMP runtime is loaded")
        with self.assertRaisesRegex(RuntimeError, "solver error"):
            with photochem_utils.photochem_openmp_threads(2):
                self.assertEqual(openmp_threads(), dict.fromkeys(original, 2))
                raise RuntimeError("solver error")
        self.assertEqual(openmp_threads(), original)

    def test_failed_evolve_stops_before_reading_or_replacing_state(self):
        profile = (
            "alt press temp den CO2 OH\n"
            "1 1 200 3.62e19 0.99 1e-5\n"
            "2 0.8 200 2.90e19 0.99 1e-5\n"
        )
        atm = {
            "alt": torch.tensor([[1000.0, 2000.0]]),
            "temp": torch.tensor([[200.0, 200.0]]),
            "pres": torch.tensor([[50000.0, 80000.0]]),
            "xCO2": torch.tensor([[0.98, 0.99]]),
        }
        trace = {"CO2": atm["xCO2"].clone(), "OH": torch.tensor([[1e-5, 1e-5]])}
        pc = Mock()
        pc.var = SimpleNamespace()
        pc.wrk = SimpleNamespace(usol=object())
        pc.gas_fluxes.return_value = ({}, {})
        pc.evolve.return_value = False

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "atmosphere.txt"
            checkpoint.write_text(profile)
            with (
                patch.object(photochem_utils, "EvoAtmosphere", return_value=pc) as constructor,
                patch.object(photochem_utils, "configure_particle_condensation"),
                patch.object(photochem_utils, "close_bulk_condensate_boundary"),
            ):
                with self.assertRaisesRegex(RuntimeError, "Photochem failed to advance the requested 60 seconds"):
                    photochem_utils.run_photochem_onestep_andplot(
                        trace, None, str(Path(directory) / "evolve.bin"), checkpoint,
                        atm, 60.0, False, "settings.yaml", "mechanism.yaml", "CO2",
                        "spectrum.txt", 1e4, 0.0, 10.0, torch.tensor([[2.0, 1.0]]),
                        ["CO2"], ["xCO2"], ("xCO2",), "CO2",
                    )
            self.assertEqual(checkpoint.read_text(), profile)
            self.assertNotEqual(Path(constructor.call_args.args[3]), checkpoint)
            self.assertFalse(Path(constructor.call_args.args[3]).exists())

        pc.gas_fluxes.assert_called_once()
        pc.out2atmosphere_txt.assert_not_called()
        pc.production_and_loss.assert_not_called()


if __name__ == "__main__":
    unittest.main()
