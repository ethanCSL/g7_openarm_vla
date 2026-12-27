import numpy as np
import pytest

from g7_openarm_residual_rl.guard import Limiter, wrapped
from g7_openarm_residual_rl.observe import View
from g7_openarm_residual_rl.settings import Correction, Guard


def view(policy=(0,) * 6, measured=(0,) * 6, push=(0,) * 6, aside=(0,) * 6, other=(0,) * 6):
    six = [np.array([v], dtype=float) for v in (measured, policy, push)]
    return View(
        np.eye(4)[None], *six, np.zeros((1, 7)), *(np.array([v], float) for v in (aside, other))
    )


def test_the_offset_stays_within_size_and_rate():
    limiter = Limiter(Correction(), Guard())
    last = limiter.offset.copy()
    for _ in range(100):
        limiter.correct(np.full((1, 6), 50.0), np.zeros((1, 6)), 0.02)
        assert np.all(np.abs(limiter.offset - last) <= limiter.rate * 0.02 + 1e-12)
        last = limiter.offset.copy()
    np.testing.assert_allclose(limiter.offset[0], limiter.size)
    limiter.correct(np.full((1, 6), np.nan), np.zeros((1, 6)), 0.02)
    assert np.all(np.isfinite(limiter.offset))


def test_away_from_the_parts_the_offset_goes_and_the_policy_is_followed():
    limiter = Limiter(Correction(), Guard())
    limiter.offset[:] = 3.0
    far = np.array([[-30.0, 0, 0, 0, 0, 0]])
    for _ in range(50):
        limiter.correct(np.ones((1, 6)), far, 0.02)
    np.testing.assert_allclose(limiter.offset, 0.0, atol=1e-12)
    coords, _ = limiter.command(view(policy=(20.0, 0, 0, 0, 0, 0), measured=far[0]))
    np.testing.assert_allclose(coords[0, 0], 20.0)


def test_a_scale_shrinks_the_correction():
    limiter = Limiter(Correction(), Guard())
    limiter.scale = 0.25
    for _ in range(200):
        limiter.correct(np.ones((1, 6)), np.zeros((1, 6)), 0.02)
    np.testing.assert_allclose(limiter.offset[0], 0.25 * limiter.size)
    limiter.scale = 0.0
    limiter.correct(np.ones((1, 6)), np.zeros((1, 6)), 0.02)
    np.testing.assert_allclose(limiter.offset, 0.0)


def test_the_lead_is_limited_and_shrinks_with_the_push():
    guard = Guard()
    limiter = Limiter(Correction(), guard)
    leads = []
    for push in np.linspace(0.0, 2.0 * guard.budget[0], 41):
        coords, _ = limiter.command(view(policy=(50.0, 0, 0, 0, 0, 0), push=(push, 0, 0, 0, 0, 0)))
        leads.append(coords[0, 0])
    assert leads[0] == pytest.approx(guard.lead[0])
    assert np.all(np.diff(leads) <= 1e-12)
    assert leads[20] == pytest.approx(0.0, abs=1e-9)  # at the budget it pushes no harder
    assert leads[-1] < 0.0  # over it, it goes back
    # The other way round it is the same.
    coords, _ = limiter.command(view(policy=(-50.0, 0, 0, 0, 0, 0), push=(-25.0, 0, 0, 0, 0, 0)))
    assert coords[0, 0] == pytest.approx(0.0, abs=1e-9)


def test_the_holding_hand_gives_way_too():
    limiter = Limiter(Correction(), Guard())
    _, aside = limiter.command(view(aside=(30.0, 0, 0, 0, 0, 0), other=(-10.0, 0, 0, 0, 0, 0)))
    assert aside[0, 0] == pytest.approx(limiter.lead[0])
    _, aside = limiter.command(view(other=(-50.0, 0, 0, 0, 0, 0)))
    assert aside[0, 0] > 0.0


def test_a_hand_gets_rid_of_its_push_before_it_opens():
    guard = Guard()
    limiter = Limiter(Correction(), guard)
    heavy = view(policy=(5.0, 0, 0, 0, 0, 0), push=(15.0, 0, 0, 0, 0, 0))
    opening = np.array([False])
    assert limiter.grip(opening, heavy, 0.01)[0]
    coords, _ = limiter.command(heavy)
    assert coords[0, 0] < 0.0  # back, whatever the policy wants
    assert not limiter.grip(opening, view(), 0.01)[0]  # light: open
    limiter.reset()
    waited = 0
    while limiter.grip(opening, heavy, 0.01)[0]:
        waited += 1
    assert waited == pytest.approx(guard.unload / 0.01, abs=2)  # but not for ever


def test_turns_take_the_short_way():
    np.testing.assert_allclose(wrapped(np.array([0, 0, 0, 0, 0, 350.0]))[5], -10.0)
