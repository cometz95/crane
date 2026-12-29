import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch

    from crane_functions import (
        Rgas_SI,
        SaturationData,
        bulk_condensation_step_limits,
        calc_precip_rates,
        calc_surface_balance_pre_pchem,
        molecular_flux_to_mass_change,
        pay_photochem_energy_bill,
        solve_condensation_temperature,
    )
    from photochem_utils import (
        clear_bulk_particle_from_initial_state,
        close_bulk_condensate_boundary,
        configure_particle_condensation,
    )
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "AMARS runtime dependencies are not installed")
class CondensationOperatorEnergyTests(unittest.TestCase):
    @staticmethod
    def atmospheric_species_mass(atmosphere, key, molar_mass):
        partial_pressure = atmosphere["pres"] * atmosphere[key]
        return torch.sum(
            partial_pressure
            * molar_mass
            * atmosphere["dz"]
            / (8.314462618 * atmosphere["temp"])
        )

    def test_pressure_boundary_flux_and_initial_exchange_pay_surface_latent_energy(self):
        molecular_flux = 1.3e16
        dt = 500.0
        latent_heat = 2.856e6
        molar_mass = 0.01801534
        heat_capacity = 5.0e6
        initial_temperature = 270.0

        saturation = SimpleNamespace(
            mu=molar_mass,
            latent_heat=lambda temperature: latent_heat,
        )
        properties = SimpleNamespace(saturation_data=saturation)
        for initial_exchange in (0.0, 4e18, -8e18):
            with self.subTest(initial_exchange=initial_exchange):
                boundary = {"btemp": torch.tensor([initial_temperature])}
                surface_energy, clamp_energy, vapor_energy = pay_photochem_energy_bill(
                    {"H2O": molecular_flux},
                    dt,
                    boundary,
                    heat_capacity,
                    ["xH2O"],
                    [properties],
                    ["press"],
                    100.0,
                    400.0,
                    "CO2",
                    initial_boundary_exchange={"H2O": initial_exchange},
                )
                supplied_mass = molecular_flux_to_mass_change(
                    molecular_flux + initial_exchange / dt, molar_mass, dt
                )
                expected_energy = -supplied_mass * latent_heat
                self.assertAlmostEqual(surface_energy, expected_energy)
                self.assertAlmostEqual(vapor_energy, -expected_energy)
                self.assertEqual(clamp_energy.item(), 0.0)
                self.assertAlmostEqual(
                    boundary["btemp"].item(),
                    initial_temperature + expected_energy / heat_capacity,
                )

    def test_bulk_particle_is_cleared_from_initial_state(self):
        state = {
            "CO2": torch.tensor([[0.9, 0.8]]),
            "CO2aer": torch.tensor([[0.1, 0.2]]),
        }

        clear_bulk_particle_from_initial_state(state, "CO2")

        self.assertTrue(torch.equal(state["CO2aer"], torch.zeros((1, 2))))
        self.assertTrue(
            torch.equal(state["CO2"], torch.tensor([[0.9, 0.8]]))
        )

    def test_bulk_condensate_uses_closed_photochem_boundary(self):
        starting_profile = {"den": [15.0, 10.0], "CO2": [0.8, 0.8]}

        class PhotochemStub:
            def __init__(self):
                self.dat = SimpleNamespace(
                    nq=2,
                    species_names=["CO2", "H2O"],
                )
                self.wrk = SimpleNamespace(
                    usol=torch.tensor(
                        [[99.0, 8.0], [2.0, 1.0]]
                    ).numpy()
                )
                self.boundary_call = None

            def set_lower_bc(self, species, bc_type, flux):
                self.boundary_call = (species, bc_type, flux)

        pc = PhotochemStub()
        close_bulk_condensate_boundary(pc, "CO2", starting_profile)

        self.assertEqual(pc.boundary_call, ("CO2", "flux", 0.0))
        self.assertEqual(pc.wrk.usol[0, 0], 12.0)
        self.assertEqual(pc.wrk.usol[0, 1], 8.0)

    def test_amars_condensates_are_disabled_only_in_photochem(self):
        class CondensationParameters:
            smooth_factor = None
            k_cond = None
            k_evap = None

        particle_names = ["H2Oaer", "CO2aer", "H2Saer", "S8aer"]
        pc = SimpleNamespace(
            dat=SimpleNamespace(
                np=len(particle_names),
                species_names=particle_names + ["H2O", "CO2", "H2S"],
            ),
            var=SimpleNamespace(
                cond_params=[
                    CondensationParameters() for _ in particle_names
                ]
            ),
        )

        configure_particle_condensation(
            pc,
            pchem_k_cond=100.0,
            pchem_k_evap=2.0,
            pchem_smooth_factor=10.0,
            amars_condensate_keys=("xH2O", "xCO2", "xH2S"),
        )

        for params in pc.var.cond_params[:3]:
            self.assertEqual(params.k_cond, 0.0)
            self.assertEqual(params.k_evap, 0.0)
            self.assertEqual(params.smooth_factor, 10.0)

        self.assertEqual(pc.var.cond_params[3].k_cond, 100.0)
        self.assertEqual(pc.var.cond_params[3].k_evap, 2.0)

    def test_missing_photochem_particle_is_rejected(self):
        pc = SimpleNamespace(
            dat=SimpleNamespace(np=1, species_names=["H2Oaer"]),
            var=SimpleNamespace(
                cond_params=[
                    SimpleNamespace(
                        smooth_factor=None,
                        k_cond=None,
                        k_evap=None,
                    )
                ]
            ),
        )

        with self.assertRaisesRegex(ValueError, "H2Saer"):
            configure_particle_condensation(
                pc,
                pchem_k_cond=100.0,
                pchem_k_evap=2.0,
                pchem_smooth_factor=10.0,
                amars_condensate_keys=("xH2O", "xH2S"),
            )

    def test_temperature_solution_conserves_latent_and_sensible_energy(self):
        latent_heat = 600_000.0

        class ConstantSaturation:
            mu = 0.044

            @staticmethod
            def sat_pressure(temperature):
                return torch.zeros_like(temperature)

            @staticmethod
            def latent_heat(temperature):
                return torch.full_like(temperature, latent_heat)

        initial_temperature = torch.tensor([[200.0]])
        rho_vapor_initial = torch.tensor([[0.02]])
        layer_thickness = torch.tensor([[1.0]])
        heat_capacity = torch.tensor([[1_000.0]])
        air_mass = torch.tensor([[10.0]])
        alpha = torch.tensor([[0.5]])
        active = torch.tensor([[True]])

        final_temperature = solve_condensation_temperature(
            initial_temperature, ConstantSaturation(), 1.0, rho_vapor_initial,
            layer_thickness, heat_capacity * air_mass, alpha, active, "xCO2",
        )

        condensed_mass = rho_vapor_initial * layer_thickness * alpha
        latent_energy_released = latent_heat * condensed_mass.sum()
        sensible_gain = (
            heat_capacity
            * air_mass
            * (final_temperature - initial_temperature)
        ).sum()
        relative_error = abs(
            (sensible_gain - latent_energy_released) / latent_energy_released
        )

        self.assertLess(float(relative_error), 0.01)

    def test_atmospheric_co2_fallout_closes_energy_above_pressure_frost_point(self):
        from scipy.optimize import brentq

        # Values from the AMARS CO2aer fit, expressed in SI units.
        saturation = SaturationData(
            a_c=16_359_080.0, b_c=0.0,
            a_v=607_012.982886, b_v=-101.491436,
            a_s=607_012.982886, b_s=-101.491436,
            T_critical=304.13, T_triple=216.58, T_ref=250.0,
            P_ref=3_402_228.68, mu=0.04401,
        )
        # Include strong supersaturation, near-saturation with partial and
        # full adjustment, a dry layer, and zero kinetic adjustment.
        initial = torch.tensor([[150.0, 120.0, 168.9, 157.85, 175.0, 150.0]])
        pressure_frost = torch.tensor([[169.0, 190.0, 169.0, 157.8654, 169.0, 169.0]])
        pressure = saturation.sat_pressure(pressure_frost)
        alpha = torch.tensor([[0.6, 1.0, 0.6, 1.0, 1.0, 0.0]])
        dz = 3_000.0
        cp = 750.0
        atmosphere = {
            "temp": initial,
            "pres": pressure,
            "xCO2": torch.ones_like(initial),
            "dz": torch.full_like(initial, dz),
        }
        options = SimpleNamespace(
            cp=torch.full_like(initial, cp), mean_mol_weight=saturation.mu, grav=3.711,
        )
        properties = SimpleNamespace(saturation_data=saturation, density=1167.0)
        with patch("crane_functions.calc_alpha", return_value=alpha):
            _, (condensed_mass,), warming, _, _, pressure_change, _ = calc_precip_rates(
                atmosphere, initial, options, [properties], 1000.0,
                ["xCO2"], 1.0, "CO2", 1.0, 1.0, torch.ones_like(initial), ["xCO2"],
            )

        for layer, (t0, partial_pressure, fraction) in enumerate(
            zip(initial[0].tolist(), pressure[0].tolist(), alpha[0].tolist())
        ):
            with self.subTest(layer=layer):
                initial_mass = partial_pressure * saturation.mu * dz / (Rgas_SI * t0)

                def mass_at(temperature):
                    vapor_at_saturation = (
                        saturation.sat_pressure(temperature) * saturation.mu * dz
                        / (Rgas_SI * temperature)
                    )
                    return fraction * max(0.0, initial_mass - vapor_at_saturation)

                def energy_error(temperature):
                    sensible = cp * initial_mass * (temperature - t0)
                    return sensible - saturation.latent_heat(temperature) * mass_at(temperature)

                reference = brentq(energy_error, t0, 215.0)
                final_temperature = t0 + warming[0, layer].item()
                mass = condensed_mass[0, layer].item()
                self.assertAlmostEqual(final_temperature, reference, delta=2e-6)
                self.assertAlmostEqual(mass, mass_at(reference), delta=1e-4)
                released = saturation.latent_heat(final_temperature) * mass
                sensible = cp * initial_mass * (final_temperature - t0)
                energy_tolerance = cp * initial_mass * 1e-6 + 1e-7 * abs(sensible)
                self.assertAlmostEqual(sensible, released, delta=energy_tolerance)

        self.assertAlmostEqual(pressure_change.item(), -options.grav * condensed_mass.sum().item())

    def test_bulk_timestep_resolves_water_frost_and_fallout(self):
        saturation = SaturationData(
            a_c=179_316_100.0, b_c=0.0,
            a_v=2_841_421.0, b_v=-1399.732,
            a_s=2_746_884.0, b_s=418.1527,
            T_critical=647.0, T_triple=273.15, T_ref=373.15,
            P_ref=101_420.0, mu=0.01801534,
        )
        frost_temperature = 250.0
        frost_pressure = saturation.sat_pressure(frost_temperature)
        options = SimpleNamespace(
            mean_mol_weight=0.02, cp=torch.tensor([[1200.0]]), rho_rt_cutoff=1e-5,
        )
        atmosphere = {
            "temp": torch.tensor([[260.0]]),
            "pres": torch.tensor([[2 * frost_pressure * 260.0 / frost_temperature]]),
            "xH2O": torch.tensor([[0.5]]),
            "dz": torch.tensor([[1000.0]]),
        }
        cooling = torch.tensor([[-0.002]])
        frost_dt, fallout_dt, _ = bulk_condensation_step_limits(
            atmosphere, options, "xH2O", saturation, cooling, 10_000.0, 100.0, 0.1,
        )
        self.assertLessEqual(frost_dt, 5000.0)
        self.assertAlmostEqual(frost_dt, 5000.0, delta=0.05)
        self.assertEqual(fallout_dt, math.inf)

        atmosphere["temp"] = torch.tensor([[frost_temperature]])
        atmosphere["pres"] = torch.tensor([[2 * frost_pressure]])
        _, _, previous = bulk_condensation_step_limits(
            atmosphere, options, "xH2O", saturation, cooling, 10_000.0, 100.0, 0.1,
        )
        frost_dt, fallout_dt, next_fallout = bulk_condensation_step_limits(
            atmosphere, options, "xH2O", saturation, 2 * cooling, 50_000.0, 100.0, 0.1,
            previous_fallout=previous, previous_dt=10_000.0,
        )
        self.assertEqual(frost_dt, math.inf)
        self.assertGreater(previous.item(), 0)
        self.assertAlmostEqual(next_fallout.item(), 2 * previous.item())
        self.assertLess(fallout_dt, 50_000.0)
        self.assertAlmostEqual(fallout_dt, math.sqrt(2 * 0.1 * 10_000 / previous.item()))

    def test_surface_evaporation_stops_at_bottom_layer_saturation(self):
        class Saturation:
            mu = 0.044

            @staticmethod
            def sat_pressure(temperature):
                return torch.full_like(temperature, 10.0)

            @staticmethod
            def latent_heat(temperature):
                return torch.full_like(temperature, 1_000.0)

        properties = SimpleNamespace(
            density=1.0,
            saturation_data=Saturation(),
        )
        atmosphere = {
            "pres": torch.tensor([[100.0]]),
            "temp": torch.tensor([[200.0]]),
            "dz": torch.tensor([1_000.0]),
            "xSO2": torch.tensor([[0.02]]),
        }
        ice_before = 1.0
        mass_before = self.atmospheric_species_mass(
            atmosphere, "xSO2", Saturation.mu
        )

        with patch(
            "crane_functions.calc_Tfrost",
            return_value=torch.tensor([150.0]),
        ):
            ice, *_ = calc_surface_balance_pre_pchem(
                surf_forcing=torch.tensor([200.0]),
                atm=atmosphere,
                bc={"btemp": torch.tensor([250.0])},
                cSurf=1.0,
                dt=1.0,
                all_harp_condensate_keys=["xSO2"],
                all_condensate_properties_list=[properties],
                total_precip_rates=[0.0],
                bulk_condensate_key="",
                bc_types=["flux"],
                surface_ice_reservoirs={"xSO2": ice_before},
                options=SimpleNamespace(grav=3.711),
                Tmin=100.0,
                Tmax=400.0,
                harp_species_dict=["xSO2"],
            )

        partial_pressure = atmosphere["pres"] * atmosphere["xSO2"]
        mass_after = self.atmospheric_species_mass(
            atmosphere, "xSO2", Saturation.mu
        )
        evaporated_mass = ice_before - ice["xSO2"]

        self.assertAlmostEqual(partial_pressure.item(), 10.0)
        self.assertAlmostEqual(
            (mass_after - mass_before).item(),
            evaporated_mass.item(),
        )

    def test_bulk_surface_phase_exchange_conserves_mass(self):
        class Saturation:
            mu = 0.044

            @staticmethod
            def sat_pressure(temperature):
                return torch.full_like(temperature, 10.0)

            @staticmethod
            def latent_heat(temperature):
                return torch.full_like(temperature, 1_000.0)

        properties = SimpleNamespace(
            density=1.0,
            saturation_data=Saturation(),
        )
        atmosphere = {
            "pres": torch.tensor([[100.0]]),
            "temp": torch.tensor([[200.0]]),
            "dz": torch.tensor([1_000.0]),
            "xCO2": torch.tensor([[0.2]]),
        }
        mass_before = self.atmospheric_species_mass(
            atmosphere, "xCO2", Saturation.mu
        )

        with patch(
            "crane_functions.calc_Tfrost",
            return_value=torch.tensor(150.0),
        ):
            ice, *_ = calc_surface_balance_pre_pchem(
                surf_forcing=torch.tensor([0.0]),
                atm=atmosphere,
                bc={"btemp": torch.tensor([149.0])},
                cSurf=100.0,
                dt=1.0,
                all_harp_condensate_keys=["xCO2"],
                all_condensate_properties_list=[properties],
                total_precip_rates=[0.0],
                bulk_condensate_key="CO2",
                bc_types=["press"],
                surface_ice_reservoirs={"xCO2": 0.0},
                options=SimpleNamespace(grav=3.711),
                Tmin=100.0,
                Tmax=400.0,
                harp_species_dict=["xCO2"],
            )

        mass_after = self.atmospheric_species_mass(
            atmosphere, "xCO2", Saturation.mu
        )
        total_mass_change = mass_after - mass_before + ice["xCO2"]
        self.assertAlmostEqual(total_mass_change.item(), 0.0)

    def test_bulk_pressure_accumulator_accepts_changing_tensor_shapes(self):
        class Saturation:
            mu = 0.044

            @staticmethod
            def latent_heat(temperature):
                return torch.full_like(temperature, 1_000.0)

        properties = SimpleNamespace(
            density=1.0,
            saturation_data=Saturation(),
        )
        atmosphere = {
            "pres": torch.tensor([[100.0]]),
            "temp": torch.tensor([[200.0]]),
            "dz": torch.tensor([1_000.0]),
            "xCO2": torch.tensor([[0.2]]),
        }
        frost_temperatures = [torch.tensor(150.0), torch.tensor(150.0)] + [
            torch.tensor([150.0]) for _ in range(9)
        ]

        with patch(
            "crane_functions.calc_Tfrost",
            side_effect=frost_temperatures,
        ):
            _, pressure_change, *_ = calc_surface_balance_pre_pchem(
                surf_forcing=torch.tensor(0.0),
                atm=atmosphere,
                bc={"btemp": torch.tensor(149.0)},
                cSurf=100.0,
                dt=1.0,
                all_harp_condensate_keys=["xCO2"],
                all_condensate_properties_list=[properties],
                total_precip_rates=[0.0],
                bulk_condensate_key="CO2",
                bc_types=["press"],
                surface_ice_reservoirs={"xCO2": 0.0},
                options=SimpleNamespace(grav=3.711),
                Tmin=100.0,
                Tmax=400.0,
                harp_species_dict=["xCO2"],
            )

        self.assertEqual(pressure_change.numel(), 1)

    def test_surface_ledger_accepts_mixed_scalar_shapes(self):
        class Saturation:
            mu = 0.044

            @staticmethod
            def latent_heat(temperature):
                return torch.full_like(temperature, 1_000.0)

        properties = SimpleNamespace(
            density=1.0,
            saturation_data=Saturation(),
        )
        atmosphere = {
            "pres": torch.tensor([[100.0]]),
            "temp": torch.tensor([[200.0]]),
            "dz": torch.tensor([1_000.0]),
            "xA": torch.tensor([[0.1]]),
            "xB": torch.tensor([[0.1]]),
        }

        with patch(
            "crane_functions.calc_Tfrost",
            return_value=torch.tensor(300.0),
        ):
            _, _, _, _, energy = calc_surface_balance_pre_pchem(
                surf_forcing=torch.tensor(0.0),
                atm=atmosphere,
                bc={"btemp": torch.tensor(250.0)},
                cSurf=100.0,
                dt=1.0,
                all_harp_condensate_keys=["xA", "xB"],
                all_condensate_properties_list=[properties, properties],
                total_precip_rates=[0.1, torch.tensor([0.1])],
                bulk_condensate_key="",
                bc_types=["flux", "flux"],
                surface_ice_reservoirs={"xA": 0.0, "xB": 0.0},
                options=SimpleNamespace(grav=3.711),
                Tmin=100.0,
                Tmax=400.0,
                harp_species_dict=["xA", "xB"],
            )

        self.assertEqual(energy["phase_energy_change"].numel(), 1)


if __name__ == "__main__":
    unittest.main()
