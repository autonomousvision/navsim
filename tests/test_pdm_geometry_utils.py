import numpy as np
from nuplan.common.actor_state.state_representation import StateSE2

from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import (
    convert_absolute_to_relative_se2_array,
)


def test_relative_se2_array_two_dimensional():
    origin = StateSE2(1.0, 2.0, np.pi / 2)
    states = np.array([[1.0, 3.0, np.pi / 2], [2.0, 2.0, 2 * np.pi]])

    out = convert_absolute_to_relative_se2_array(origin, states)

    np.testing.assert_allclose(out, [[1.0, 0.0, 0.0], [0.0, -1.0, -np.pi / 2]], atol=1e-12)


def test_relative_se2_array_batched_matches_single():
    rng = np.random.default_rng(0)
    origin = StateSE2(5.0, -3.0, 0.7)
    states = rng.uniform(-50.0, 50.0, size=(3, 4, 3))
    states[..., 0] = 30.0  # x far outside (-pi, pi], so wrongly normalizing it shows

    out = convert_absolute_to_relative_se2_array(origin, states)

    assert out.shape == states.shape
    for i in range(states.shape[0]):
        np.testing.assert_allclose(out[i], convert_absolute_to_relative_se2_array(origin, states[i]))
    assert np.all(out[..., 2] > -np.pi) and np.all(out[..., 2] <= np.pi)
