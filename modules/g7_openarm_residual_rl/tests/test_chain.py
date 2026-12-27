"""The chain used in training against the programs that run on the robot."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from g7_openarm_residual_rl import chain

WORK = np.array([0.15, 0.0, 0.0, -np.pi / 2 + 0.15, 0.0, 0.0, 0.0])
HOME = np.array([-0.301, 0.0, 0.0, -2.268, 0.0, 0.0, -0.931])


@pytest.fixture(scope="module")
def solver():
    pytest.importorskip("osqp")
    ik = pytest.importorskip("g7_openarm_wbc.ik_solver")
    return ik.G7OpenArmLQR()


def _messages(q, dq=None):
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_

    from g7_openarm_idl import Odom_default
    from g7_openarm_utils.layout import ARM_JOINT, low_idx

    low, odom = unitree_hg_msg_dds__LowState_(), Odom_default()
    odom.quaternion.w = 1.0
    for i, joint in enumerate(ARM_JOINT):
        low.motor_state[low_idx(joint)].q = float(q[i])
        low.motor_state[low_idx(joint)].dq = 0.0 if dq is None else float(dq[i])
    return low, odom


def _pose(message, T):
    quat = Rotation.from_matrix(T[:3, :3]).as_quat()
    p, o = message.position, message.orientation
    p.x, p.y, p.z = map(float, T[:3, 3])
    o.x, o.y, o.z, o.w = map(float, quat)


def _hands(solver, low, odom):
    """J, p, R of both hands as the WBC sees them."""
    from g7_openarm_pinnzoo import build_lib_x
    from g7_openarm_utils.layout import KinBody
    from g7_openarm_wbc.utils import quat_residual_jacobian

    x = build_lib_x(solver.model, low, odom)
    state, Jkin = solver.task_state_from_x_lib(x), solver.task_kinematic_jacobian(x)
    J, p, R = np.zeros((2, 6, 7)), np.zeros((2, 3)), np.zeros((2, 3, 3))
    for i, (body, pose, part) in enumerate(
        (
            (KinBody.L_TCP, state.left_pose, solver.u_left_slice),
            (KinBody.R_TCP, state.right_pose, solver.u_right_slice),
        )
    ):
        block = Jkin[solver.kin_slice[body], :][:, part]
        w, x_, y, z = pose.quat / np.linalg.norm(pose.quat)
        B = 0.5 * np.array([[-x_, -y, -z], [w, z, -y], [-z, w, x_], [y, -x_, w]])
        J[i, :3], J[i, 3:] = block[:3], 4.0 * B.T @ quat_residual_jacobian(block[3:], pose.quat)
        p[i], R[i] = pose.pos, Rotation.from_quat([x_, y, z, w]).as_matrix()
    return J, p, R


@pytest.mark.parametrize("size", [(0.002, 1.0), (0.015, 8.0)])
def test_joint_speeds_are_the_wbcs(solver, size):
    from g7_openarm_idl import Target_default

    rng, worst = np.random.default_rng(0), []
    for _ in range(20):
        q = np.r_[HOME, WORK] + rng.uniform(-0.15, 0.15, 14)
        q[3] += 0.4  # away from the limits: there the MPC gives the work to the other joints
        low, odom = _messages(q)
        J, p, R = _hands(solver, low, odom)
        goal = np.tile(np.eye(4), (2, 1, 1))
        for i in range(2):
            goal[i, :3, 3] = p[i] + rng.normal(size=3) * size[0]
            turn = Rotation.from_rotvec(np.radians(rng.normal(size=3) * size[1])).as_matrix()
            goal[i, :3, :3] = turn @ R[i]
        target = Target_default()
        _pose(target.left_target, goal[0])
        _pose(target.right_target, goal[1])
        # A base that must stand still, as in the arm-only mode the parts are assembled in.
        fixed = np.zeros(3) if solver.u_left_slice.start == 3 else None
        for _ in range(3):  # OSQP starts from its last answer and is not exact in the first
            real = solver.solve_once(low, odom, target, base_velocity=fixed)[3:17]
        ours = chain.hand_velocity_law(J, p, R, goal, q.reshape(2, 7)).reshape(-1)
        worst.append(np.linalg.norm(real - ours) / np.linalg.norm(real))
    assert np.median(worst) < 0.02 and np.max(worst) < 0.1, worst


def test_references_are_the_lowlevels():
    pytest.importorskip("osqp")
    generator = pytest.importorskip("g7_openarm_lowlevel.reference_generator")
    rng = np.random.default_rng(1)
    start = np.r_[HOME, WORK]
    low, _ = _messages(start)
    real, ours = generator.ReferenceGenerator(), chain.LowLevel(1)
    real.initialize(low)
    ours.reset(0, start)
    M = np.diag(np.tile([0.4, 0.4, 0.2, 0.2, 0.01, 0.01, 0.01], 2))
    held = np.zeros(14)
    wanted = np.zeros(14)
    for tick in range(300):
        if tick % 25 == 0:
            wanted = rng.normal(size=14) * np.tile([0.1, 0.1, 0.2, 0.2, 0.5, 0.3, 0.5], 2)
        # A robot that follows half the way and is held back by something from then on.
        q = start + 0.5 * (ours.q[0] - start) * (tick < 150) + held * (tick >= 150)
        if tick == 149:
            held = q - start
        low, _ = _messages(q)
        real.generate(low, wanted, M, np.zeros(14))
        ours.follow(wanted[None], q[None])
        np.testing.assert_allclose(ours.q[0], real.q_ref, atol=2e-3)
    np.testing.assert_allclose(ours.dq[0], real.dq_ref, atol=2e-2)


def test_push_grows_while_the_target_is_ahead_and_stops_where_the_lowlevel_lets_go():
    low, q = chain.LowLevel(1), np.r_[HOME, WORK]
    low.reset(0, q)
    wanted = np.zeros((1, 14))
    wanted[0, 7] = 0.05  # rad/s: the hand is held and its target 1 cm ahead
    seen = []
    for _ in range(600):
        low.follow(wanted, q[None])
        seen.append(low.q[0, 7] - q[7])
    assert seen[100] == pytest.approx(0.05 * 1.0, abs=0.015)
    assert 0.05 < seen[-1] < 0.09 and abs(seen[-1] - seen[-100]) < 1e-3
