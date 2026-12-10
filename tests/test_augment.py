"""학습용 변형(mission1/augment.py) 시험. ROS가 없으면 건너뛴다."""
import numpy as np
import pytest

pytest.importorskip('rclpy')
from mission1.augment import augment_image, augment_sensors  # noqa: E402
from mission1.scene import make_scene  # noqa: E402


def test_image():
    raw = np.full((576, 1024, 3), 40, np.uint8)
    sc = make_scene(0)
    sc['sun'] = dict(direction=[-.5, -.5, -.7], diffuse=[.24, .23, .21])
    run = lambda s: augment_image(raw, sc, [0., 0., 0.], np.random.default_rng(s))
    a, b, c = run(1), run(1), run(2)
    # 시드가 같으면 같고, 다르면 달라야 하며, 원본은 그대로여야 한다
    assert a.shape == raw.shape and (a == b).all() and (a != c).any() and (raw == 40).all()


def test_sensors():
    # '감지 없음'(0)은 그대로 0, 초음파는 0 또는 2cm~4m
    for s in range(50):
        scan, us = augment_sensors([0.] * 180 + [2.] * 180, [0., .02, 3.99, 1., 1., 0.], np.random.default_rng(s))
        assert (scan[:180] == 0).all() and us[0] == us[5] == 0
        assert ((us == 0) | ((us >= .02) & (us <= 4))).all()
