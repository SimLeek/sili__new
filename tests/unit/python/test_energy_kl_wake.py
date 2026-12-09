"""The energy changes measured in sili_quartz (docs/research/energy.rst: soft_kl, unit_kl, fire_wake_gradient, reactivity_per_token):
the soft-count KL priors (population and per-unit) with a gradient, the wake gradient on by default,
and the per-token setpoint error and its check."""

import warnings

import numpy as np
import pytest

from sili.energy import (
    REACTIVITY_DEFAULT,
    REACTIVITY_MAX,
    REACTIVITY_WARN,
    WAKE_GRADIENT,
    EnergyDynamics,
    check_reactivity,
    kl_bernoulli,
    population_kl,
    soft_active,
    unit_kl,
)
from sili.tensor import Tensor, clamp, sigmoid

BASE = {"drive": 0.15, "activation_cost": 0.08, "precision": 0.04, "density": 0.05, "p": 0.5}


def _t(x):
    return Tensor(np.asarray(x, dtype=np.float32))


def test_sigmoid_and_clamp_ops():
    x = _t([-50.0, -1.0, 0.0, 1.0, 50.0])
    s = sigmoid(x)
    assert np.allclose(s.data, 1 / (1 + np.exp(-np.array([-50.0, -1.0, 0.0, 1.0, 50.0]))), atol=1e-7)
    s.sum().backward()
    assert np.allclose(x.grad, s.data * (1 - s.data))
    y = _t([-1.0, 0.5, 2.0])
    c = clamp(y, 0.0, 1.0)
    c.sum().backward()
    assert np.allclose(c.data, [0.0, 0.5, 1.0]) and np.allclose(y.grad, [0.0, 1.0, 0.0])


def test_kl_helpers_match_the_formulas():
    rng = np.random.default_rng(0)
    pre = rng.normal(size=(64, 24)).astype(np.float32)
    act = soft_active(_t(pre), 0.1, 0.05)
    a = 1 / (1 + np.exp(-(pre - 0.1) / 0.05))
    assert np.allclose(act.data, a, atol=1e-6)
    r = np.clip(a.mean(1), 1e-5, 1 - 1e-5)
    manual = (r * np.log(r / 0.1) + (1 - r) * np.log((1 - r) / 0.9)).mean()
    assert np.isclose(float(population_kl(act, 0.1).data), manual, rtol=1e-5)
    u = np.clip(a.mean(0), 1e-5, 1 - 1e-5)
    manual_u = (u * np.log(u / 0.1) + (1 - u) * np.log((1 - u) / 0.9)).mean()
    assert np.isclose(float(unit_kl(act, 0.1).data), manual_u, rtol=1e-5)
    assert abs(float(kl_bernoulli(_t([0.1]), 0.1).data.sum())) < 1e-7


def test_kl_masks_skip_units_that_do_not_count():
    act = _t([[1.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    mask = np.array([[True, True, False], [True, True, False]])
    expect = float(kl_bernoulli(_t([0.5, 0.5]), 0.2).data.mean())
    assert np.isclose(float(population_kl(act, 0.2, mask).data), expect, rtol=1e-6)


def test_soft_kl_has_a_gradient_that_quiets_a_busy_layer_count_mode_has_none():
    cfg = BASE | {"p": 1.0, "precision": 1.0, "reactivity": 0.0, "fire_wake_gradient": None}
    h = _t(np.full((4, 32), 0.15))
    _, aux, _ = EnergyDynamics(**cfg)(h)
    aux.backward()
    assert (np.asarray(h.grad) > 0).all()  # the share sits far above density 0.05: lower |h|
    h2 = _t(np.full((4, 32), 0.15))
    _, aux2, _ = EnergyDynamics(**(cfg | {"kl_mode": "count", "unit_precision": 0.0}))(h2)
    aux2.backward()
    assert h2.grad is None or np.allclose(h2.grad, 0.0)


def test_unit_precision_defaults_to_precision_and_tracks_rates():
    ed = EnergyDynamics(**(BASE | {"p": 1.0}))
    assert ed.unit_precision == ed.precision
    for _ in range(5):
        ed(_t(np.random.default_rng(1).normal(size=(8, 16))))
    assert ed.unit_rate is not None and ed.unit_rate.shape == (16,)
    assert EnergyDynamics(**(BASE | {"unit_precision": 0.0})).unit_precision == 0.0


def test_wake_gradient_is_on_by_default_and_reaches_fired_neurons():
    ed = EnergyDynamics(**(BASE | {"p": 1.0, "reactivity": 0.0, "precision": 0.0, "exploration": 0.0}))
    assert ed.fire_wake_gradient == WAKE_GRADIENT
    ed.energy = np.full((32,), 1.99, dtype=np.float32)  # all fire on this call
    ed.steps_since_fired = np.zeros(32, dtype=np.int64)
    h = _t(np.zeros(32))
    out, aux, _ = ed(h)
    aux.backward()
    assert np.allclose(out.data, 2.0) and np.allclose(np.abs(h.grad), WAKE_GRADIENT)


def test_check_reactivity_thresholds():
    assert REACTIVITY_DEFAULT < REACTIVITY_WARN < REACTIVITY_MAX
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_reactivity(REACTIVITY_DEFAULT) == REACTIVITY_DEFAULT
    with pytest.warns(UserWarning):
        check_reactivity(REACTIVITY_WARN * 1.01)
    with pytest.raises(ValueError):
        check_reactivity(REACTIVITY_MAX * 1.01)
    assert check_reactivity(2.0, limit=None, warn=False) == 2.0


def test_setpoint_error_is_per_token():
    """The same reactivity gives the same total pull on 20 and 2000 tokens (averaged over tokens),
    and a one-token call is the old sum."""
    grads = []
    for t in (20, 2000):
        ed = EnergyDynamics(**(BASE | {"p": 1.0, "precision": 0.0, "reactivity": 0.03, "exploration": 0.0}))
        h = _t(np.full((t, 8), 0.5, dtype=np.float32))
        _, aux, _ = ed(h)
        aux.backward()
        grads.append(float(np.abs(h.grad).sum()))
    assert np.isclose(grads[0], grads[1], rtol=1e-4)


def test_energy_dynamics_checks_reactivity_per_call():
    with pytest.raises(ValueError, match="EnergyDynamics"):
        EnergyDynamics(**(BASE | {"reactivity": 2.0}))(_t(np.zeros((2000, 8))))
    EnergyDynamics(**(BASE | {"reactivity": 2.0, "reactivity_limit": None}))(_t(np.zeros((2000, 8))))
