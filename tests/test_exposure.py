import numpy as np
import pytest

from p6tpt.exposure import unsupported_component, unsupported_exposure


def test_exposure_is_scale_and_basis_rotation_invariant() -> None:
    weights = np.array([0.5, -0.2, 0.4, 0.3])
    basis = np.eye(4)[:, :2]
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    expected = unsupported_exposure(weights, basis)
    assert unsupported_exposure(7.5 * weights, basis) == pytest.approx(expected)
    assert unsupported_exposure(weights, basis @ rotation) == pytest.approx(expected)


def test_pythagorean_decomposition() -> None:
    weights = np.array([1.0, 2.0, 3.0])
    basis = np.array([[1.0], [0.0], [0.0]])
    component = unsupported_component(weights, basis)
    assert unsupported_exposure(weights, basis) == pytest.approx(component @ component / (weights @ weights))


def test_zero_portfolio_is_undefined() -> None:
    with pytest.raises(ValueError):
        unsupported_exposure(np.zeros(3), np.eye(3)[:, :1])

