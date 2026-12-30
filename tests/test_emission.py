"""Regression tests for emission radiative transfer and retrieval fixes."""
import numpy as np
import pytest

from POSEIDON.constants import R_Sun, R_J, M_J
from POSEIDON.core import (
    create_star, create_planet, define_model, make_atmosphere,
    read_opacities, compute_spectrum, wl_grid_constant_R,
)

P = np.logspace(2, -7, 100)
wl = wl_grid_constant_R(0.6, 5.0, 100)
R_p = 1.3 * R_J


@pytest.fixture(scope='module')
def emission_system():
    star = create_star(R_Sun, 6000.0, 4.4, 0.0, wl=wl)
    planet = create_planet('TestPlanet', R_p, mass=0.7 * M_J, T_eq=1400.0, d=1.0, a_p=7.5e9)
    return star, planet


def _run_spectrum(system, model, PT=(1200.0,), X=(-4.0,), kind='emission', **kwargs):
    star, planet = system
    use_photosphere_radius = kwargs.pop('use_photosphere_radius', True)
    atmosphere = make_atmosphere(planet, model, P, 10.0, R_p, np.array(PT), np.array(X), **kwargs)
    opac = read_opacities(model, wl, T_fine=np.arange(300, 3010, 10.0),
                          log_P_fine=np.arange(-6.0, 2.2, 0.2), testing=True)
    opac['sigma_stored'][:] = 0.0
    return atmosphere, compute_spectrum(planet, star, model, atmosphere, opac, wl,
                                        spectrum_type=kind,
                                        use_photosphere_radius=use_photosphere_radius)


def test_emission_photosphere_radius(emission_system):
    radii = []
    for scattering in (False, True):
        m = define_model('PhotosphereTest', ['H2', 'He'], ['H2O'], thermal_scattering=scattering)
        atmosphere, F = _run_spectrum(emission_system, m, kind='emission')
        _, F_0 = _run_spectrum(emission_system, m, kind='emission', use_photosphere_radius=False)
        radii.append(np.sqrt(F / F_0) * R_p)
    np.testing.assert_allclose(radii[0], radii[1], rtol=1e-6)
    assert np.all(radii[0] < 0.99 * atmosphere['r'][-1, 0, 0])


def test_direct_dayside_and_nightside_emission(emission_system):
    m = define_model('DaysideTest', ['H2', 'He'], ['H2O'],
                     PT_profile='gradient', PT_dim=2, TwoD_type='D-N')
    kw = dict(PT=[1500.0, 600.0, 1800.0], geometry_params=np.array([30.0]))
    day = _run_spectrum(emission_system, m, kind='direct_dayside_emission', **kw)[1]
    night = _run_spectrum(emission_system, m, kind='direct_nightside_emission', **kw)[1]
    assert np.all(day[wl > 3.0] > night[wl > 3.0])


def test_patchy_grey_cloud_with_scattering_and_reflection(emission_system):
    # Thermal scattering with patchy grey cloud deck
    F = [
        _run_spectrum(
            emission_system,
            define_model('PatchyThermal', ['H2', 'He'], ['H2O'],
                         cloud_model='MacMad17', cloud_type='deck', cloud_dim=2,
                         PT_profile='gradient', thermal_scattering=True),
            PT=[800.0, 2500.0], kind='emission', use_photosphere_radius=False,
            cloud_params=np.array([-3.0, f]),
        )[1]
        for f in (0.0, 0.5, 1.0)
    ]
    assert np.all(F[0][wl < 2.0] > 1.5 * F[2][wl < 2.0])
    np.testing.assert_allclose(F[1], 0.5 * (F[0] + F[2]))

    # Reflection with patchy grey cloud deck (both full grid and 5 um cut)
    for cut_5um in (False, True):
        R = [
            _run_spectrum(
                emission_system,
                define_model('PatchyRefl', ['H2', 'He'], ['H2O'],
                             cloud_model='MacMad17', cloud_type='deck', cloud_dim=2,
                             PT_profile='gradient', thermal=False, reflection=True,
                             reflection_up_to_5um=cut_5um),
                PT=[800.0, 2500.0], kind='emission', use_photosphere_radius=False,
                cloud_params=np.array([-3.0, f]),
            )[1]
            for f in (0.0, 0.5, 1.0)
        ]
        assert np.max(np.abs(R[0] - R[2])) > 0.0
        np.testing.assert_allclose(R[1], 0.5 * (R[0] + R[2]))
