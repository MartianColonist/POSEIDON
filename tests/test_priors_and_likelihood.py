"""Regression tests for retrieval priors, chemistry bounds, and instrument binning."""
import copy
import numpy as np
import pytest

from POSEIDON.constants import R_Sun, R_J, M_J
from POSEIDON.core import (
    create_star, create_planet, define_model, make_atmosphere,
    read_opacities, wl_grid_constant_R, set_priors,
)
from POSEIDON.instrument import init_instrument
import POSEIDON.retrieval as retrieval

P = np.logspace(2, -7, 100)
wl = wl_grid_constant_R(0.6, 5.0, 100)
R_p = 1.3 * R_J
DATA = {'err_data': np.full(5, 1.0e-4)}


@pytest.fixture(scope='module')
def retrieval_system():
    star = create_star(R_Sun, 6000.0, 4.4, 0.0, wl=wl)
    planet = create_planet('TestPlanet', R_p, mass=0.7 * M_J, T_eq=1400.0, d=1.0, a_p=7.5e9)
    return star, planet


def _model(**kwargs):
    return define_model('PriorTest', ['H2', 'He'], ['H2O'], **kwargs)


def test_set_priors_does_not_mutate_inputs(retrieval_system):
    star, planet = retrieval_system
    ranges = {'R_p_ref': [1.1 * R_J, 1.5 * R_J]}
    first = copy.deepcopy(set_priors(planet, star, _model(), DATA, {}, ranges))
    second = set_priors(planet, star, _model(), DATA, {}, ranges)
    assert ranges['R_p_ref'] == [1.1 * R_J, 1.5 * R_J]
    assert first['prior_ranges']['R_p_ref'] == second['prior_ranges']['R_p_ref'] == pytest.approx([1.1, 1.5])

    # Calling set_priors twice without passing prior_ranges must not leak defaults
    small_planet = create_planet('SmallPlanet', 0.3 * R_J, mass=0.05 * M_J, T_eq=700.0)
    p1 = copy.deepcopy(set_priors(planet, star, _model(), DATA))
    p2 = set_priors(small_planet, star, _model(), DATA)
    assert p1['prior_ranges']['R_p_ref'] == pytest.approx([0.85 * 1.3, 1.15 * 1.3])
    assert p2['prior_ranges']['R_p_ref'] == pytest.approx([0.85 * 0.3, 1.15 * 0.3])


def test_chem_eq_default_priors(retrieval_system):
    star, planet = retrieval_system
    priors = set_priors(planet, star, _model(X_profile='chem_eq'), DATA, {}, {})
    assert priors['prior_ranges']['log_Met'] == [-0.9, 3.9]
    assert priors['prior_ranges']['C_to_O'] == [0.3, 1.9]
    assert priors['prior_types']['log_Met'] == 'uniform'
    assert priors['prior_types']['C_to_O'] == 'uniform'


def test_temperature_outside_chemistry_grid_rejected(retrieval_system):
    grid = {
        'grid': 'fastchem',
        'T_grid': np.array([300.0, 4000.0]),
        'P_grid': np.array([1.0e-7, 1.0e2]),
        'Met_grid': np.array([0.1, 100.0]),
        'C_to_O_grid': np.array([0.1, 2.0]),
        'log_X_grid': np.full((1, 2, 2, 2, 2), -4.0),
    }
    in_bounds = make_atmosphere(
        retrieval_system[1], _model(X_profile='chem_eq'), P, 10.0, R_p,
        np.array([1000.0]), np.array([0.55, 0.0]), chemistry_grid=grid,
    )
    assert in_bounds['is_physical'] is True
    for temp in (200.0, 4500.0):
        atmosphere = make_atmosphere(
            retrieval_system[1], _model(X_profile='chem_eq'), P, 10.0, R_p,
            np.array([temp]), np.array([0.55, 0.0]), chemistry_grid=grid,
        )
        assert atmosphere['is_physical'] is False


def _draw_priors(m, prior_ranges, n_draws=500):
    star = create_star(R_Sun, 6000.0, 4.4, 0.0, wl=wl)
    planet = create_planet('TestPlanet', R_p, mass=0.7 * M_J, T_eq=1400.0)
    priors = set_priors(planet, star, m, DATA, {}, copy.deepcopy(prior_ranges))
    store = {}
    orig_run = retrieval.pymultinest.run
    retrieval.pymultinest.run = lambda LogLikelihood, Prior, n_dims, **kwargs: store.update(Prior=Prior, n=n_dims)
    try:
        retrieval.PyMultiNest_retrieval(
            planet, star, m, None, DATA, priors['prior_types'], priors['prior_ranges'],
            'transmission', wl, P, 10.0, R_p, 1e-2, 0.17, 2, 4, len(m['param_names']),
            None, None, None, None, None, None, None, None, False, None,
        )
    finally:
        retrieval.pymultinest.run = orig_run
    cube = np.random.default_rng(0).random((n_draws, store['n']))
    for row in cube:
        store['Prior'](row, store['n'], store['n'])
    return dict(zip(m['param_names'], cube.T))


def test_delta_log_x_priors_2d_and_3d():
    m3d = _model(PT_profile='gradient', PT_dim=3, X_profile='gradient', X_dim=3,
                 species_EM_gradient=['H2O'], species_DN_gradient=['H2O'],
                 species_vert_gradient=['H2O'])
    samples_3d = _draw_priors(m3d, {'log_X': [-12, -1], 'Delta_log_X': [-4, 4]})
    assert samples_3d['Delta_log_H2O_term_high'].min() < -2.0
    assert samples_3d['Delta_log_H2O_DN_high'].max() > 2.0

    m2d = _model(PT_profile='gradient', PT_dim=2, TwoD_type='E-M',
                 X_profile='two-gradients', X_dim=2,
                 species_EM_gradient=['H2O'], species_vert_gradient=['H2O'])
    samples_2d = _draw_priors(m2d, {'log_X': [-12, -1]})
    for level in ('high', 'mid'):
        bar = samples_2d['log_H2O_bar_term_' + level]
        delta = samples_2d['Delta_log_H2O_term_' + level]
        assert np.all(bar + np.abs(delta) / 2.0 <= -1.0 + 1e-9)
        assert np.all(bar - np.abs(delta) / 2.0 >= -12.0 - 1e-9)


def test_empty_data_bin_raises():
    w = wl_grid_constant_R(1.0, 5.3, 1000)
    with pytest.raises(Exception, match='too coarse'):
        init_instrument(w, np.array([4.0]), np.array([4.0 / 2700.0 / 2.0]), 'JWST_NIRSpec_G395H')


def test_clr_prior_respects_custom_limit():
    rng = np.random.default_rng(0)
    draws_low = np.array([retrieval.CLR_Prior(rng.random(3), -15.0) for _ in range(5000)])
    assert draws_low[draws_low[:, 1] != -50.0].min() < -13.0

    draws_high = np.array([retrieval.CLR_Prior(rng.random(3), -8.0) for _ in range(5000)])
    valid = draws_high[draws_high[:, 1] != -50.0]
    assert len(valid) > 0
    assert valid.min() >= -8.0 - 1e-9


def test_pelletier_pt_penalty_normalisation(retrieval_system, monkeypatch):
    star, planet = retrieval_system
    monkeypatch.setattr(retrieval, 'bin_spectrum_to_data', lambda *args: 0)
    m = _model(PT_profile='Pelletier', number_P_knots=5, PT_penalty=True)
    opac = read_opacities(m, wl, T_fine=np.arange(300, 3010, 10.0),
                          log_P_fine=np.arange(-6.0, 2.2, 0.2), testing=True)
    opac['sigma_stored'][:] = 0.0
    ln_prior = [
        retrieval.forward_model(
            np.array([1.3] + [1000.0] * 5 + [sigma, -4.0]),
            planet, star, m, opac, None, wl, P, 10.0,
            None, 1e-2, 0.17, 2, 4, 'transmission',
            *[None] * 6, np.array([0.0]), None, False, None,
        )[3]
        for sigma in (100.0, 1000.0)
    ]
    assert ln_prior[0] - ln_prior[1] == pytest.approx(np.log(10.0))
