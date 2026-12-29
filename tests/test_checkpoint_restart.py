import ast
import math
import os
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import xarray as xr

    from crane_functions import clear_step_outputs, merge_ncs
except ImportError:
    np = None
    xr = None


CHECKPOINT_FUNCTION_NAMES = {
    "has_step_zero_record",
    "infer_averaged_restart_step",
    "select_latest_step_candidate",
    "select_newer_step_candidate",
    "missing_restart_fields",
}
source_tree = ast.parse(
    (Path(__file__).resolve().parents[1] / "crane_functions.py").read_text()
)
checkpoint_nodes = [
    node
    for node in source_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in CHECKPOINT_FUNCTION_NAMES
]
checkpoint_namespace = {"math": math}
exec(
    compile(
        ast.Module(body=checkpoint_nodes, type_ignores=[]),
        "crane_functions.py",
        "exec",
    ),
    checkpoint_namespace,
)
infer_averaged_restart_step = checkpoint_namespace[
    "infer_averaged_restart_step"
]
select_latest_step_candidate = checkpoint_namespace[
    "select_latest_step_candidate"
]
select_newer_step_candidate = checkpoint_namespace[
    "select_newer_step_candidate"
]
missing_restart_fields = checkpoint_namespace["missing_restart_fields"]


class RestartInitializationTests(unittest.TestCase):
    def test_pressure_normalization_is_only_run_on_fresh_start(self):
        amars = ast.parse((Path(__file__).resolve().parents[1] / "amars.py").read_text())
        (normalization,) = [
            node for node in ast.walk(amars)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "update_p_dens"
        ]
        fresh_start_branches = [
            branch for node in ast.walk(amars)
            if isinstance(node, ast.If)
            and ast.unparse(node.test) == "not load_from_checkpoint"
            for branch in node.body
        ]
        self.assertTrue(any(normalization in ast.walk(branch) for branch in fresh_start_branches))


class AveragedCheckpointRestartTests(unittest.TestCase):
    def test_step_zero_record_is_not_counted_as_a_merge_block(self):
        self.assertEqual(
            infer_averaged_restart_step(
                num_points=306,
                merge_step=10,
                first_tot_time=0.0,
                first_dt=0.0,
            ),
            3050,
        )

    def test_file_without_initialized_record_counts_every_block(self):
        self.assertEqual(
            infer_averaged_restart_step(
                num_points=305,
                merge_step=10,
                first_tot_time=5.0,
                first_dt=1.0,
            ),
            3050,
        )

    def test_invalid_restart_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            infer_averaged_restart_step(0, 10, 0.0, 0.0)
        with self.assertRaises(ValueError):
            infer_averaged_restart_step(1, 0, 0.0, 0.0)

    def test_snapshot_fallback_uses_real_world_modified_time(self):
        candidates = [
            (10000.0, 3000, "most-recently-modified.nc"),
            (9000.0, 3057, "highest-model-time.nc"),
        ]
        self.assertEqual(
            select_latest_step_candidate(candidates),
            candidates[0],
        )

    def test_snapshot_step_does_not_break_equal_modified_times(self):
        candidates = [
            (10000.0, 3056, "first-file.nc"),
            (10000.0, 9999, "higher-step-file.nc"),
        ]
        self.assertEqual(
            select_latest_step_candidate(candidates),
            candidates[0],
        )

    def test_newer_step_wins_over_averaged_output(self):
        candidate = (10001.0, 3057, "newer-step.nc")
        self.assertEqual(
            select_newer_step_candidate([candidate], 10000.0),
            candidate,
        )

    def test_averaged_output_wins_when_step_is_not_newer(self):
        candidates = [(10000.0, 3057, "same-age-step.nc")]
        self.assertIsNone(
            select_newer_step_candidate(candidates, 10000.0)
        )

    def test_incomplete_step_file_is_missing_restart_state(self):
        available = {"surface_temp", "alt", "pres", "xCO2", "xH2O"}
        self.assertEqual(
            missing_restart_fields(available, ["xCO2", "xH2O"]),
            ["temp"],
        )


@unittest.skipIf(xr is None, "NetCDF runtime dependencies are not installed")
class OutputMergeRestartTests(unittest.TestCase):
    @staticmethod
    def write_step(filename, step, dt):
        xr.Dataset(
            {
                "time": [float(step)],
                "tot_time": ("time", [float(step)]),
                "dt": ("time", [float(dt)]),
                "value": ("time", [float(step)]),
            }
        ).to_netcdf(filename, format="NETCDF4")

    def test_merge_uses_exact_block_and_saves_mean_dt(self):
        with tempfile.TemporaryDirectory() as directory:
            main_nc = os.path.join(directory, "out.nc")
            xr.Dataset(
                {
                    "time": [0.0],
                    "tot_time": ("time", [0.0]),
                    "dt": ("time", [0.0]),
                    "value": ("time", [0.0]),
                }
            ).to_netcdf(
                main_nc,
                format="NETCDF4",
                unlimited_dims=["time"],
            )

            for step in range(1, 11):
                self.write_step(
                    os.path.join(directory, f"output_case_{step}.nc"),
                    step,
                    step,
                )
            self.write_step(
                os.path.join(directory, "output_stale_999.nc"),
                999,
                1.0,
            )

            merge_ncs(main_nc, directory, end_step=10, merge_step=10)

            with xr.open_dataset(main_nc) as dataset:
                self.assertEqual(dataset.sizes["time"], 2)
                self.assertAlmostEqual(float(dataset["dt"].isel(time=-1)), 5.5)
                expected_weighted_time = sum(i * i for i in range(1, 11)) / sum(range(1, 11))
                self.assertAlmostEqual(
                    float(dataset["tot_time"].isel(time=-1)),
                    expected_weighted_time,
                )

            self.assertTrue(
                os.path.exists(os.path.join(directory, "output_stale_999.nc"))
            )
            self.assertFalse(
                os.path.exists(os.path.join(directory, "output_case_10.nc"))
            )

    def test_clear_step_outputs_removes_only_numbered_netcdf_files(self):
        with tempfile.TemporaryDirectory() as directory:
            numbered = os.path.join(directory, "output_case_17.nc")
            unrelated = os.path.join(directory, "reference.nc")
            self.write_step(numbered, 17, 1.0)
            self.write_step(unrelated, 1, 1.0)

            clear_step_outputs(directory)

            self.assertFalse(os.path.exists(numbered))
            self.assertTrue(os.path.exists(unrelated))


if __name__ == "__main__":
    unittest.main()
