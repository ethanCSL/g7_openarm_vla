"""Held keys as a joystick."""

import pytest

from g7_openarm_vr.keyboard_joy import KEY_AXES, joystick


def test_each_key_is_one_way_of_one_stick():
    for key, (axis, value) in KEY_AXES.items():
        made = joystick(key, 0.5)
        assert made.pop(axis) == 0.5 * value and not any(made.values())


def test_keys_add_up_and_opposite_ones_cancel_out():
    assert not any(joystick("").values())
    assert not any(joystick("wsadqe").values())
    assert joystick("wsd") == joystick("d")
    both = joystick("wq")
    assert both == {name: joystick("w")[name] + joystick("q")[name] for name in both}


def test_diagonally_is_no_faster():
    made = joystick("wa", 0.8)
    assert made["lx"] ** 2 + made["ly"] ** 2 == pytest.approx(0.64)
    assert abs(made["lx"]) == abs(made["ly"])
