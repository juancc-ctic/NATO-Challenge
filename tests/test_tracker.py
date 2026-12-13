import types

import numpy as np

from src.tracker import Track, update


def test_update_survives_singular_innovation():
    track = Track(
        track_id="id_0",
        split_group="test:S1:I1",
        state=np.zeros(6),
        covariance=np.zeros((6, 6)),
    )
    measurement = types.SimpleNamespace(
        kind="position",
        H=np.zeros((3, 6)),
        R=np.zeros((3, 3)),
        z=np.zeros(3),
        sensor_type="radar",
        class_norm=None,
        serial_norm=None,
    )

    update(track, measurement, 0, {})

    assert np.isfinite(track.state).all()
    assert np.isfinite(track.covariance).all()
