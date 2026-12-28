import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def find_function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function {name} not found")


class OutputSchemaSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.amars_source = (ROOT / "amars.py").read_text()
        cls.crane_tree = ast.parse(
            (ROOT / "crane_functions.py").read_text()
        )
        cls.rt_tree = ast.parse((ROOT / "amars_rt.py").read_text())

    def test_step_writer_does_not_accept_persisted_energy_diagnostics(self):
        writer = find_function(self.crane_tree, "write_step_nc")
        argument_names = [argument.arg for argument in writer.args.args]
        self.assertNotIn("Esys", argument_names)
        self.assertNotIn("energy_diagnostics", argument_names)

        strings = {
            node.value
            for node in ast.walk(writer)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
        }
        self.assertNotIn("Esys", strings)
        self.assertFalse(
            any(value.startswith("energy_") for value in strings)
        )

    def test_main_schema_has_no_energy_diagnostic_variables(self):
        initializer = find_function(self.crane_tree, "init_main_nc")
        strings = {
            node.value
            for node in ast.walk(initializer)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
        }
        self.assertNotIn("Esys", strings)
        self.assertFalse(
            any(value.startswith("energy_") for value in strings)
        )

    def test_radiation_options_calls_heat_capacity_cp(self):
        options_class = next(
            node
            for node in self.rt_tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "RadiationModelOptions"
        )
        constructor = find_function(options_class, "__init__")
        argument_names = [
            argument.arg for argument in constructor.args.args
        ]
        self.assertIn("cp", argument_names)
        self.assertNotIn("cv", argument_names)

    def test_restart_requires_current_surface_ice_schema(self):
        self.assertIn(
            "Restart file is missing required surface-ice variables",
            self.amars_source,
        )
        self.assertNotIn(
            "restart_surface_ice_reservoirs.get(",
            self.amars_source,
        )
        self.assertFalse((ROOT / "restart_state.py").exists())


if __name__ == "__main__":
    unittest.main()
