"""Regression tests for transmission geometry, clouds, and multidimensional grids."""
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
def transmission_system():
    star = create_star(R_Sun, 6000.0, 4.4, 0.0, wl=wl)
    planet = create_planet('TestPlanet', R_p, mass=0.7 * M_J, T_eq=1400.0, d=1.0, a_p=7.5e9)
    return star, planet


def _run_transmission(system, model, PT=(1200.0,), X=(-4.0,), y_p=0.0, **kwargs):
    star, planet = system
    atmosphere = make_atmosphere(planet, model, P, 10.0, R_p, np.array(PT), np.array(X), **kwargs)
    opac = read_opacities(model, wl, T_fine=np.arange(300, 3010, 10.0),
                          log_P_fine=np.arange(-6.0, 2.2, 0.2), testing=True)
    opac['sigma_stored'][:] = 0.0
    return atmosphere, compute_spectrum(planet, star, model, atmosphere, opac, wl,
                                        spectrum_type='transmission', y_p=np.array([y_p]))


def test_uniform_haze_matches_full_coverage_patchy_haze(transmission_system):
    m_1d = define_model('Haze1D', ['H2', 'He'], ['H2O'],
                        cloud_model='MacMad17', cloud_type='haze')
    m_2d = define_model('Haze2D', ['H2', 'He'], ['H2O'],
                        cloud_model='MacMad17', cloud_type='haze', cloud_dim=2)
    _, haze = _run_transmission(transmission_system, m_1d, cloud_params=np.array([4.0, -4.0]))
    _, patchy = _run_transmission(transmission_system, m_2d, cloud_params=np.array([4.0, -4.0, 1.0]))
    np.testing.assert_allclose(haze, patchy, rtol=1e-10)


def test_limb_crossing_atmosphere_returns_finite_spectrum(transmission_system):
    m = define_model('LimbTest', ['H2', 'He'], ['H2O'])
    atmosphere, full = _run_transmission(transmission_system, m)
    r_mid = 0.5 * (atmosphere['r'][0, 0, 0] + atmosphere['r'][-1, 0, 0])
    inner = _run_transmission(transmission_system, m, y_p=R_Sun - r_mid)[1]
    outer = _run_transmission(transmission_system, m, y_p=R_Sun + r_mid)[1]
    for spec in (inner, outer):
        assert np.all(np.isfinite(spec))
        assert np.all(spec >= 0.0)
    assert np.all(outer < full)
