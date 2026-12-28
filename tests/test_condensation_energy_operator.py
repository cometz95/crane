import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch

    from crane_functions import (
        calc_equilibrium_error_derivative,
        calc_surface_balance_pre_pchem,
        calc_temperature_equilibrium_error,
        molecular_flux_to_mass_change,
        newton_raphson,
        pay_photochem_energy_bill,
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
        initial_density = 12.0

        class PhotochemStub:
            def __init__(self):
                self.dat = SimpleNamespace(
                    nq=2,
                    species_names=["CO2", "H2O"],
                )
                self.var = SimpleNamespace(
                    usol_init=torch.tensor(
                        [[initial_density, 8.0], [2.0, 1.0]]
                    ).numpy()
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
        close_bulk_condensate_boundary(pc, "CO2")

        self.assertEqual(pc.boundary_call, ("CO2", "flux", 0.0))
        self.assertEqual(pc.wrk.usol[0, 0], initial_density)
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

    def test_newton_solution_conserves_latent_and_sensible_energy(self):
        latent_heat = 600_000.0

        class ConstantSaturation:
            mu = 0.044

            @staticmethod
            def sat_pressure(temperature):
                return torch.zeros_like(temperature)

            @staticmethod
            def latent_heat(temperature):
                return torch.full_like(temperature, latent_heat)

        properties = SimpleNamespace(saturation_data=ConstantSaturation())
        initial_temperature = torch.tensor([[200.0]])
        rho_vapor_initial = torch.tensor([[0.02]])
        layer_thickness = torch.tensor([[1.0]])
        heat_capacity = torch.tensor([[1_000.0]])
        air_mass = torch.tensor([[10.0]])
        alpha = torch.tensor([[0.5]])
        active = torch.tensor([[True]])

        args = (
            initial_temperature,
            "xCO2",
            "CO2",
            properties,
            1.0,
            rho_vapor_initial,
            layer_thickness,
            heat_capacity,
            air_mass,
            alpha,
        )
        final_temperature = newton_raphson(
            calc_temperature_equilibrium_error,
            calc_equilibrium_error_derivative,
            initial_temperature,
            active,
            args,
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
