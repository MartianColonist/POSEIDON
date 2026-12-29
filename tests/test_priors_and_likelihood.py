"""Regression tests for retrieval priors, chemistry bounds, and instrument binning."""
import copy
import numpy as np
import pytest

from POSEIDON.constants import R_Sun, R_J, M_J
from POSEIDON.core import (
    create_star, create_planet, define_model, make_atmosphere,
    wl_grid_constant_R, set_priors,
)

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
