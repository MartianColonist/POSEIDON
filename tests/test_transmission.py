"""Regression tests for transmission geometry, clouds, and multidimensional grids."""
import numpy as np
import pytest

from POSEIDON.constants import R_Sun, R_J, M_J
from POSEIDON.core import (
    create_star, create_planet, define_model, make_atmosphere,
    read_opacities, compute_spectrum, wl_grid_constant_R,
)
from POSEIDON.geometry import angular_grids
from POSEIDON.transmission import TRIDENT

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


def test_nightside_more_extended_than_dayside():
    planet = create_planet('TestPlanet', R_p, mass=0.7 * M_J, T_eq=1400.0)
    m = define_model('NightExtended', ['H2', 'He'], ['H2O'],
                     PT_profile='gradient', PT_dim=2, X_profile='gradient', X_dim=2,
                     TwoD_type='D-N', species_DN_gradient=['H2O'])
    depths = []
    for delta in (3.0, -3.0):
        a = make_atmosphere(planet, m, P, 10.0, R_p,
                            np.array([1200.0, 0.0, 1200.0]), np.array([-2.0, delta]),
                            geometry_params=np.array([30.0]))
        kappa = a['n'][..., None] * 1e-25
        depths.append(TRIDENT(P, a['r'], a['r_up'], a['r_low'], a['dr'], np.array([1.0]),
                              kappa, np.zeros_like(kappa), 0, 0, 0.0, 0.0, R_Sun, 0.0,
                              -90.0, 90.0, a['phi_edge'], a['theta_edge'])[0])
    assert depths[0] == pytest.approx(depths[1], rel=1e-6)


def test_terminator_edge_is_exact_zero():
    for n_slice in (2, 4, 6, 10, 12, 14, 18):
        for beta in np.arange(5.0, 70.0, 2.5):
            theta_edge = angular_grids(2, 'D-N', 2, n_slice, 0.0, beta, False, False)[3]
            assert np.any(theta_edge == 0.0)


def test_1d_pt_profile_with_2d_composition(transmission_system):
    kw = dict(X_dim=2, TwoD_type='E-M', species_EM_gradient=['H2O'])
    geometry = dict(geometry_params=np.array([30.0]))
    m_iso = define_model('Iso2DX', ['H2', 'He'], ['H2O'], PT_profile='isotherm', **kw)
    m_grad = define_model('Grad2DX', ['H2', 'He'], ['H2O'], PT_profile='gradient', **kw)
    atmosphere, iso = _run_transmission(transmission_system, m_iso, X=[-3.0, 1.0], **geometry)
    assert atmosphere['T'].shape == atmosphere['r'].shape
    _, grad = _run_transmission(transmission_system, m_grad, PT=[1200.0, 1200.0], X=[-3.0, 1.0], **geometry)
    np.testing.assert_allclose(iso, grad, rtol=1e-9)
