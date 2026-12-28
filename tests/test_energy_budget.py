import ast
import math
from pathlib import Path
import unittest


ENERGY_FUNCTION_NAMES = {
    "column_pressure_change_for_mass",
    "column_energy_residual",
    "condensation_pair_residual",
    "external_reservoir_phase_storage_rate",
    "phase_energy_change_rate",
    "phase_state_change_rate",
    "local_pressure_change_for_layer_mass",
    "layer_mass_for_local_pressure_change",
    "molecular_flux_to_mass_change",
    "precipitation_temperature_enthalpy_gap",
    "radiative_column_terms",
    "surface_phase_storage_rate",
}
source_tree = ast.parse(
    (Path(__file__).resolve().parents[1] / "crane_functions.py").read_text()
)
energy_nodes = [
    node
    for node in source_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in ENERGY_FUNCTION_NAMES
]
energy_namespace = {"N_avo": 6.022e23}
exec(
    compile(
        ast.Module(body=energy_nodes, type_ignores=[]),
        "crane_functions.py",
        "exec",
    ),
    energy_namespace,
)
globals().update(
    {
        name: energy_namespace[name]
        for name in ENERGY_FUNCTION_NAMES
    }
)


class LatentEnergyBudgetTests(unittest.TestCase):
    def assertClosed(self, residual):
        self.assertTrue(math.isclose(residual, 0.0, abs_tol=1.0e-12))

    def test_warm_surface_complete_reevaporation(self):
        latent_release = 12.5
        residual = column_energy_residual(
            net_flux_toa=0.0,
            atmospheric_storage=latent_release,
            surface_sensible_storage=-latent_release,
            surface_phase_storage=0.0,
        )
        self.assertClosed(residual)

    def test_cold_surface_complete_deposition(self):
        latent_release = 12.5
        phase_storage = surface_phase_storage_rate(
            delta_ice_masses=[0.25],
            latent_heats=[50.0],
            dt=1.0,
        )
        residual = column_energy_residual(
            net_flux_toa=0.0,
            atmospheric_storage=latent_release,
            surface_sensible_storage=0.0,
            surface_phase_storage=phase_storage,
        )
        self.assertEqual(phase_storage, -latent_release)
        self.assertClosed(residual)

    def test_partial_reevaporation(self):
        latent_heat = 50.0
        condensed_mass = 0.25
        evaporated_mass = 0.10
        atmospheric_gain = latent_heat * condensed_mass
        surface_cooling = -latent_heat * evaporated_mass
        phase_storage = surface_phase_storage_rate(
            delta_ice_masses=[condensed_mass - evaporated_mass],
            latent_heats=[latent_heat],
            dt=1.0,
        )
        residual = column_energy_residual(
            net_flux_toa=0.0,
            atmospheric_storage=atmospheric_gain,
            surface_sensible_storage=surface_cooling,
            surface_phase_storage=phase_storage,
        )
        self.assertClosed(residual)

    def test_existing_ice_evaporation(self):
        latent_heat = 50.0
        evaporated_mass = 0.10
        surface_cooling = -latent_heat * evaporated_mass
        phase_storage = surface_phase_storage_rate(
            delta_ice_masses=[-evaporated_mass],
            latent_heats=[latent_heat],
            dt=1.0,
        )
        residual = column_energy_residual(
            net_flux_toa=0.0,
            atmospheric_storage=0.0,
            surface_sensible_storage=surface_cooling,
            surface_phase_storage=phase_storage,
        )
        self.assertEqual(phase_storage, -surface_cooling)
        self.assertClosed(residual)

    def test_no_condensation(self):
        self.assertClosed(condensation_pair_residual(0.0, 0.0))
        self.assertClosed(surface_phase_storage_rate([0.0], [50.0], 1.0))
        self.assertClosed(column_energy_residual(0.0, 0.0, 0.0, 0.0))

    def test_surface_mass_uses_distinct_local_and_column_pressures(self):
        mass = 2.5
        temperature = 190.0
        molar_mass = 0.044
        dz = 1_500.0
        gravity = 3.711

        local_pressure = local_pressure_change_for_layer_mass(
            mass,
            temperature,
            molar_mass,
            dz,
        )
        recovered_layer_mass = (
            local_pressure * molar_mass * dz
            / (8.314462618 * temperature)
        )
        recovered_by_helper = layer_mass_for_local_pressure_change(
            local_pressure,
            temperature,
            molar_mass,
            dz,
        )
        column_pressure = column_pressure_change_for_mass(mass, gravity)

        self.assertTrue(
            math.isclose(recovered_layer_mass, mass, rel_tol=1.0e-15)
        )
        self.assertTrue(
            math.isclose(recovered_by_helper, mass, rel_tol=1.0e-15)
        )
        self.assertTrue(
            math.isclose(column_pressure / gravity, mass, rel_tol=1.0e-15)
        )
        self.assertNotEqual(local_pressure, column_pressure)

    def test_radiative_flux_divergence_telescopes_to_toa(self):
        net_toa, atmospheric_input, surface_input = radiative_column_terms(
            net_flux_bottom=-3.0,
            net_flux_top=2.0,
        )
        self.assertEqual(net_toa, -2.0)
        self.assertEqual(atmospheric_input, -5.0)
        self.assertEqual(surface_input, 3.0)
        self.assertClosed(net_toa - atmospheric_input - surface_input)

    def test_clamp_is_an_explicit_external_exchange(self):
        planned_radiative_input = 10.0
        clamp_exchange = -2.0
        applied_sensible_storage = 8.0
        residual = column_energy_residual(
            net_flux_toa=planned_radiative_input + clamp_exchange,
            atmospheric_storage=applied_sensible_storage,
            surface_sensible_storage=0.0,
            surface_phase_storage=0.0,
        )
        self.assertClosed(residual)

    def test_surface_funded_pressure_boundary_vapor_is_an_internal_transfer(self):
        surface_cooling = -7.5
        vapor_phase_storage = 7.5
        residual = column_energy_residual(
            net_flux_toa=0.0,
            atmospheric_storage=0.0,
            surface_sensible_storage=surface_cooling,
            surface_phase_storage=vapor_phase_storage,
        )
        self.assertClosed(residual)

    def test_pressure_boundary_energy_uses_gross_flux_not_inventory_change(self):
        molecular_flux = 1.3e16
        molar_mass = 0.01801534
        latent_heat = 2.856e6
        dt = 500.0

        supplied_mass = molecular_flux_to_mass_change(
            molecular_flux,
            molar_mass,
            dt,
        )
        surface_cooling = -supplied_mass * latent_heat / dt
        vapor_phase_gain = supplied_mass * latent_heat / dt

        self.assertGreater(supplied_mass, 0.0)
        self.assertClosed(
            column_energy_residual(
                net_flux_toa=0.0,
                atmospheric_storage=0.0,
                surface_sensible_storage=surface_cooling,
                surface_phase_storage=vapor_phase_gain,
            )
        )

    def test_pressure_boundary_precipitation_enters_external_reservoir(self):
        atmospheric_latent_heating = 12.5
        external_reservoir_storage = (
            external_reservoir_phase_storage_rate(
                atmospheric_latent_heating,
                dt=1.0,
            )
        )
        residual = column_energy_residual(
            net_flux_toa=0.0,
            atmospheric_storage=atmospheric_latent_heating,
            surface_sensible_storage=0.0,
            surface_phase_storage=external_reservoir_storage,
        )
        self.assertEqual(external_reservoir_storage, -12.5)
        self.assertClosed(residual)

    def test_exact_event_phase_energy_with_temperature_dependent_latent_heat(self):
        exact_rate = phase_energy_change_rate(
            mass_changes=[-0.25, -0.25],
            latent_heats_at_events=[40.0, 60.0],
            dt=1.0,
        )
        final_temperature_approximation = surface_phase_storage_rate(
            delta_ice_masses=[-0.50],
            latent_heats=[60.0],
            dt=1.0,
        )
        self.assertEqual(exact_rate, 25.0)
        self.assertEqual(final_temperature_approximation, 30.0)

    def test_phase_state_finite_difference_includes_changing_latent_heat(self):
        rate = phase_state_change_rate(
            old_masses=[1.0],
            new_masses=[1.0],
            old_latent_heats=[40.0],
            new_latent_heats=[60.0],
            dt=2.0,
        )
        self.assertEqual(rate, -10.0)

    def test_precipitation_temperature_enthalpy_gap(self):
        gap = precipitation_temperature_enthalpy_gap(
            condensed_masses=[0.25],
            latent_heats_at_condensation=[60.0],
            latent_heats_at_surface=[40.0],
            dt=1.0,
        )
        self.assertEqual(gap, 5.0)

    def test_complete_operator_ledger_exposes_only_known_latent_gaps(self):
        net_flux_toa = 10.0
        atmospheric_radiative_storage = 6.0
        condensation_release = 12.0
        condensation_pair_error = 0.2
        atmospheric_latent_storage = (
            condensation_release + condensation_pair_error
        )

        surface_radiative_storage = 4.0
        surface_evaporation_cooling = -5.0
        photochem_surface_cooling = -2.0
        surface_sensible_storage = (
            surface_radiative_storage
            + surface_evaporation_cooling
            + photochem_surface_cooling
        )

        surface_ice_phase_storage = -6.0
        photochem_vapor_phase_storage = 2.0
        total_phase_storage = (
            surface_ice_phase_storage
            + photochem_vapor_phase_storage
        )

        residual = column_energy_residual(
            net_flux_toa=net_flux_toa,
            atmospheric_storage=(
                atmospheric_radiative_storage
                + atmospheric_latent_storage
            ),
            surface_sensible_storage=surface_sensible_storage,
            surface_phase_storage=total_phase_storage,
        )

        # Condensation released 12, while surface evaporation plus retained
        # ice account for 11.  The remaining 1 is the precip-temperature
        # enthalpy gap; the other 0.2 is the condensation solver pair error.
        known_gap = 1.0 + condensation_pair_error
        self.assertTrue(math.isclose(residual, -known_gap, abs_tol=1.0e-12))
        self.assertClosed(residual + known_gap)

    def test_short_column_regression(self):
        residuals = [
            column_energy_residual(4.0, 1.5, 2.5, 0.0),
            column_energy_residual(4.0, 2.0, 2.5, -0.5),
            column_energy_residual(-1.0, 0.5, -1.25, -0.25),
        ]
        mean_absolute_residual = sum(abs(value) for value in residuals) / len(residuals)
        self.assertLess(mean_absolute_residual, 0.25)


if __name__ == "__main__":
    unittest.main()
