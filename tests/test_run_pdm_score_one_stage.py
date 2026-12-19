import numpy as np
import pandas as pd
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.planning.script.run_pdm_score_one_stage import create_scene_aggregators


def test_create_scene_aggregators_without_adjacent_frames():
    # splits with non-overlapping scenes, like trainval, have no adjacent frame pairs
    score_df = pd.DataFrame(
        {
            "token": ["a", "b"],
            "valid": [True, True],
            "ego_simulated_states": [None, None],
        }
    )

    out = create_scene_aggregators({}, score_df, TrajectorySampling(num_poses=40, interval_length=0.1))

    assert list(out["token"]) == ["a", "b"]
    assert "ego_simulated_states" not in out.columns
    assert np.isnan(out["two_frame_extended_comfort"]).all()
