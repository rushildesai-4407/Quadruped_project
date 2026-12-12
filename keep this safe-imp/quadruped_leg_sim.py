#!/usr/bin/env python3
"""
2-DOF quadruped leg simulation (hip pitch + knee pitch) using Peter Corke's
Robotics Toolbox for Python.

Covers:
  1. Kinematic model            (standard Denavit-Hartenberg, RevoluteDH)
  2. Forward kinematics         (toolbox fkine, checked against closed form)
  3. Inverse kinematics         (closed-form geometric solution, 2R planar)
  4. Jacobian                   (toolbox jacob0, checked against analytic)
  5. Path planning              (cubic Bezier swing + linear stance, gait cycle)
  6. Motion planning            (quintic / minimum-jerk time scaling)
  7. Velocity control           (resolved-rate control, damped least squares,
                                 closed-loop with position feedback)
  8. Simulation + plots + animation

Install:   pip install roboticstoolbox-python spatialmath-python matplotlib numpy
Run:       python quadruped_leg_sim.py              (animation + plots)
           python quadruped_leg_sim.py --no-anim    (plots only)
           python quadruped_leg_sim.py --save       (save PNG/GIF, no window)
"""

import argparse
import numpy as np
import matplotlib

import roboticstoolbox as rtb
from spatialmath import SE3

# ----------------------------------------------------------------------------
# 0. PARAMETERS  (edit these to match your real leg)
# ----------------------------------------------------------------------------
L1 = 0.20            # thigh length  [m]  (hip  -> knee)
L2 = 0.20            # shank length  [m]  (knee -> foot)

Q_MIN = np.deg2rad([-175.0, -150.0])   # joint lower limits [rad]
Q_MAX = np.deg2rad([-5.0,    150.0])   # joint upper limits [rad]
QD_MAX = np.deg2rad([400.0, 400.0])    # joint velocity limits [rad/s]

# Gait / trajectory parameters
FOOT_Z0 = -0.28      # nominal foot height below hip  [m]
STEP_LEN = 0.10      # stride length                  [m]
STEP_H = 0.05        # swing clearance height         [m]
T_CYCLE = 1.0        # gait period                    [s]
DUTY = 0.5           # fraction of the cycle in stance (foot on ground)
N_CYCLES = 3

# Controller parameters
DT = 0.005           # control period [s]  (200 Hz)
KP = 25.0            # Cartesian position feedback gain [1/s]
LAMBDA0 = 0.05       # max damping for damped least squares
W0 = 0.01            # manipulability threshold below which damping is added
TAU_ACT = 0.02       # first-order lag of the joint velocity loop [s]


# ----------------------------------------------------------------------------
# 1. ROBOT MODEL
# ----------------------------------------------------------------------------
def build_leg():
    """
    Planar 2R leg as a standard-DH serial chain.

    Standard DH row = (theta, d, a, alpha):
        joint 1 (hip):  a = L1, alpha = 0
        joint 2 (knee): a = L2, alpha = 0
    With all alpha = 0 the arm moves in the base x-y plane. A real leg swings
    in the vertical x-z plane, so we rotate the base by +90 deg about x:
        DH y-axis  ->  world z-axis (up).
    Result: foot position in world frame = (x, 0, z).
    """
    leg = rtb.DHRobot(
        [
            rtb.RevoluteDH(a=L1, alpha=0, qlim=[Q_MIN[0], Q_MAX[0]]),
            rtb.RevoluteDH(a=L2, alpha=0, qlim=[Q_MIN[1], Q_MAX[1]]),
        ],
        name="QuadLeg2R",
        base=SE3.Rx(np.pi / 2),
    )
    return leg


# ----------------------------------------------------------------------------
# 2. FORWARD KINEMATICS (closed form, used to cross-check the toolbox)
# ----------------------------------------------------------------------------
def fk_analytic(q):
    """
    x = L1 cos(q1) + L2 cos(q1+q2)
    z = L1 sin(q1) + L2 sin(q1+q2)
    (q1 measured from the +x axis, counter-clockwise in the x-z plane)
    """
    q1, q2 = q
    x = L1 * np.cos(q1) + L2 * np.cos(q1 + q2)
    z = L1 * np.sin(q1) + L2 * np.sin(q1 + q2)
    return np.array([x, z])


def fk_toolbox(leg, q):
    """Foot position from the Robotics Toolbox (world x and z)."""
    T = leg.fkine(q)
    return np.array([T.t[0], T.t[2]])


# ----------------------------------------------------------------------------
# 3. INVERSE KINEMATICS (closed form / geometric, 2R planar)
# ----------------------------------------------------------------------------
def ik_analytic(x, z, knee_back=True):
    """
    Law of cosines on the triangle hip-knee-foot (r^2 = x^2 + z^2):

        cos(q2) = (r^2 - L1^2 - L2^2) / (2 L1 L2)  =: D
        q2      = +/- atan2( sqrt(1 - D^2), D )    (two solutions: elbow up/down)
        q1      = atan2(z, x) - atan2( L2 sin(q2), L1 + L2 cos(q2) )

    knee_back=True picks q2 > 0, which puts the knee behind the foot
    (like most quadruped front legs). Set False for a forward knee.

    Raises ValueError if the target is outside the workspace
    (|L1-L2| <= r <= L1+L2).
    """
    r2 = x * x + z * z
    D = (r2 - L1 ** 2 - L2 ** 2) / (2.0 * L1 * L2)
    if abs(D) > 1.0:
        # tiny numerical overshoot at the boundary is tolerated
        if abs(D) > 1.0 + 1e-9:
            raise ValueError(f"Target ({x:.3f}, {z:.3f}) is outside the workspace")
        D = np.clip(D, -1.0, 1.0)
    s2 = np.sqrt(1.0 - D * D)
    q2 = np.arctan2(s2 if knee_back else -s2, D)
    q1 = np.arctan2(z, x) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return np.array([q1, q2])


# ----------------------------------------------------------------------------
# 4. JACOBIAN
# ----------------------------------------------------------------------------
def jacobian_toolbox(leg, q):
    """
    Toolbox returns the full 6x2 geometric Jacobian in the world frame.
    We keep only the rows of linear velocity along world x (row 0) and
    world z (row 2) -> 2x2 matrix mapping qdot to [xdot, zdot].
    """
    J6 = leg.jacob0(q)
    return J6[[0, 2], :]


def jacobian_analytic(q):
    """
        | -L1 s1 - L2 s12   -L2 s12 |
    J = |                           |
        |  L1 c1 + L2 c12    L2 c12 |
    """
    q1, q2 = q
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    return np.array([[-L1 * s1 - L2 * s12, -L2 * s12],
                     [L1 * c1 + L2 * c12,   L2 * c12]])


# ----------------------------------------------------------------------------
# 5. QUINTIC TIME SCALING  (motion planning along the path)
# ----------------------------------------------------------------------------
def quintic_scaling(tau):
    """
    Minimum-jerk polynomial s(tau), tau in [0,1]:
        s   = 10 tau^3 - 15 tau^4 + 6 tau^5
        ds  = 30 tau^2 - 60 tau^3 + 30 tau^4      (ds/dtau)
    s(0)=0, s(1)=1 and velocity AND acceleration are zero at both ends, which
    gives a smooth lift-off and touch-down (no impact spikes).
    """
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    ds = 30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4
    return s, ds


# ----------------------------------------------------------------------------
# 6. FOOT PATH: stance (straight line) + swing (cubic Bezier)
# ----------------------------------------------------------------------------
class GaitTrajectory:
    """
    Returns desired foot position p(t) and velocity v(t) in the (x, z) plane.

    Phase 1 STANCE (foot on ground): foot slides backward relative to the hip
        from the front point P_front to the rear point P_rear in a straight
        line at constant speed (this is what propels the body forward).
    Phase 2 SWING (foot in the air): foot travels from P_rear back to P_front
        along a cubic Bezier curve that lifts the foot to STEP_H.

    Cubic Bezier:
        B(s)  = (1-s)^3 P0 + 3(1-s)^2 s P1 + 3(1-s) s^2 P2 + s^3 P3
        B'(s) = 3(1-s)^2 (P1-P0) + 6(1-s) s (P2-P1) + 3 s^2 (P3-P2)
    and s = quintic_scaling(tau) so that dB/dt = B'(s) * ds/dtau * dtau/dt.
    """

    def __init__(self):
        self.T_st = DUTY * T_CYCLE
        self.T_sw = (1.0 - DUTY) * T_CYCLE
        self.P_front = np.array([+STEP_LEN / 2, FOOT_Z0])
        self.P_rear = np.array([-STEP_LEN / 2, FOOT_Z0])

        # Bezier control points for the swing. Placing P1, P2 above the ends
        # and slightly beyond them gives a rounded arch of height ~STEP_H.
        # (peak height of this curve = 0.75 * control-point height)
        h = STEP_H / 0.75
        self.B = np.array([
            self.P_rear,
            self.P_rear + np.array([-0.01, h]),
            self.P_front + np.array([+0.01, h]),
            self.P_front,
        ])

    def __call__(self, t):
        t = t % T_CYCLE
        if t < self.T_st:                         # ---- stance
            tau = t / self.T_st
            p = self.P_front + tau * (self.P_rear - self.P_front)
            v = (self.P_rear - self.P_front) / self.T_st
            return p, v
        # ---- swing
        tau = (t - self.T_st) / self.T_sw
        s, ds = quintic_scaling(tau)
        P0, P1, P2, P3 = self.B
        p = ((1 - s) ** 3 * P0 + 3 * (1 - s) ** 2 * s * P1
             + 3 * (1 - s) * s ** 2 * P2 + s ** 3 * P3)
        dBds = (3 * (1 - s) ** 2 * (P1 - P0) + 6 * (1 - s) * s * (P2 - P1)
                + 3 * s ** 2 * (P3 - P2))
        v = dBds * ds / self.T_sw
        return p, v


# ----------------------------------------------------------------------------
# 7. VELOCITY CONTROL: resolved-rate with damped least squares (DLS)
# ----------------------------------------------------------------------------
def dls_inverse_velocity(J, v):
    """
    Plain inverse  qdot = J^-1 v  blows up near singularities (fully
    stretched or folded leg, where det J -> 0).  Nakamura/Wampler DLS:

        qdot = J^T (J J^T + lambda^2 I)^-1 v

    lambda is adapted from the manipulability w = |det J| (for a square J):
        lambda^2 = lambda0^2 (1 - (w/w0)^2)   if w < w0, else 0
    so the solution equals the exact inverse away from singularities.
    """
    w = abs(np.linalg.det(J))
    lam2 = LAMBDA0 ** 2 * (1.0 - (w / W0) ** 2) if w < W0 else 0.0
    return J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(2), v)


def simulate(leg, traj):
    """
    Closed-loop Cartesian velocity control:

        v_cmd    = v_des + Kp (p_des - p_actual)        feed-forward + P feedback
        qd_cmd   = DLS(J(q), v_cmd)                     resolved-rate
        qd_cmd   = clip(qd_cmd, +/- QD_MAX)             actuator velocity limit
        qd       = qd + dt/tau (qd_cmd - qd)            1st-order joint velocity loop
        q        = clip(q + qd dt, Q_MIN, Q_MAX)        integrate + joint limits
    """
    n = int(N_CYCLES * T_CYCLE / DT)
    p0, _ = traj(0.0)
    q = ik_analytic(*p0)          # start exactly on the path (IK initialisation)
    qd = np.zeros(2)

    log = {k: [] for k in ("t", "q", "qd", "p", "p_des", "v", "v_des", "q_ik")}
    for k in range(n):
        t = k * DT
        p_des, v_des = traj(t)

        p = fk_toolbox(leg, q)                    # actual foot position (FK)
        J = jacobian_toolbox(leg, q)              # current Jacobian
        v_cmd = v_des + KP * (p_des - p)          # feed-forward + feedback

        qd_cmd = dls_inverse_velocity(J, v_cmd)
        qd_cmd = np.clip(qd_cmd, -QD_MAX, QD_MAX)
        qd += (DT / TAU_ACT) * (qd_cmd - qd)
        q = np.clip(q + qd * DT, Q_MIN, Q_MAX)

        log["t"].append(t)
        log["q"].append(q.copy())
        log["qd"].append(qd.copy())
        log["p"].append(p)
        log["p_des"].append(p_des)
        log["v"].append(J @ qd)
        log["v_des"].append(v_des)
        log["q_ik"].append(ik_analytic(*p_des))   # pure-IK reference
    return {k: np.array(v) for k, v in log.items()}


# ----------------------------------------------------------------------------
# 8. SELF-CHECKS
# ----------------------------------------------------------------------------
def self_checks(leg):
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = np.array([rng.uniform(-2.8, -0.3), rng.uniform(0.2, 2.5)])
        assert np.allclose(fk_analytic(q), fk_toolbox(leg, q), atol=1e-9)
        assert np.allclose(jacobian_analytic(q), jacobian_toolbox(leg, q), atol=1e-9)
        assert np.allclose(fk_analytic(ik_analytic(*fk_analytic(q))), fk_analytic(q),
                           atol=1e-9)
    print("Self-checks passed: FK(toolbox)=FK(analytic), J(toolbox)=J(analytic), "
          "FK(IK(p))=p")


# ----------------------------------------------------------------------------
# 9. PLOTS AND ANIMATION
# ----------------------------------------------------------------------------
def make_plots(log):
    import matplotlib.pyplot as plt
    t = log["t"]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    ax[0, 0].plot(log["p_des"][:, 0], log["p_des"][:, 1], "k--", label="desired")
    ax[0, 0].plot(log["p"][:, 0], log["p"][:, 1], "r", lw=1, label="actual")
    ax[0, 0].set_title("Foot path (hip frame)")
    ax[0, 0].set_xlabel("x [m]"); ax[0, 0].set_ylabel("z [m]")
    ax[0, 0].axis("equal"); ax[0, 0].grid(True); ax[0, 0].legend()

    ax[0, 1].plot(t, np.rad2deg(log["q"][:, 0]), label="q1 hip")
    ax[0, 1].plot(t, np.rad2deg(log["q"][:, 1]), label="q2 knee")
    ax[0, 1].set_title("Joint angles"); ax[0, 1].set_ylabel("deg")
    ax[0, 1].set_xlabel("t [s]"); ax[0, 1].grid(True); ax[0, 1].legend()

    ax[1, 0].plot(t, np.rad2deg(log["qd"][:, 0]), label="qd1 hip")
    ax[1, 0].plot(t, np.rad2deg(log["qd"][:, 1]), label="qd2 knee")
    ax[1, 0].set_title("Joint velocities"); ax[1, 0].set_ylabel("deg/s")
    ax[1, 0].set_xlabel("t [s]"); ax[1, 0].grid(True); ax[1, 0].legend()

    err = np.linalg.norm(log["p_des"] - log["p"], axis=1) * 1000
    ax[1, 1].plot(t, err)
    ax[1, 1].set_title("Foot tracking error"); ax[1, 1].set_ylabel("mm")
    ax[1, 1].set_xlabel("t [s]"); ax[1, 1].grid(True)

    fig.tight_layout()
    return fig


def make_animation(leg, log, save=False):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(-0.35, 0.35); ax.set_ylim(-0.45, 0.15)
    ax.set_aspect("equal"); ax.grid(True)
    ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title("Quadruped leg: hip (0,0) -> knee -> foot")
    ax.axhline(FOOT_Z0, color="gray", lw=0.8, ls=":")
    ax.plot(log["p_des"][:, 0], log["p_des"][:, 1], "k--", lw=0.8)
    (link,) = ax.plot([], [], "o-", lw=4, color="tab:blue", ms=8)
    (trail,) = ax.plot([], [], "r-", lw=1)

    stride = 4                                  # draw every 4th sample
    frames = range(0, len(log["t"]), stride)

    def update(i):
        q = log["q"][i]
        pts = leg.fkine_all(q)                  # list of SE3: base, link1, link2
        xs = [T.t[0] for T in pts]
        zs = [T.t[2] for T in pts]
        link.set_data(xs, zs)
        trail.set_data(log["p"][:i, 0], log["p"][:i, 1])
        return link, trail

    anim = FuncAnimation(fig, update, frames=frames, interval=DT * stride * 1000,
                         blit=True)
    if save:
        anim.save("leg_animation.gif", writer="pillow", fps=int(1 / (DT * stride)))
    return fig, anim


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-anim", action="store_true", help="skip animation")
    ap.add_argument("--save", action="store_true",
                    help="save leg_plots.png / leg_animation.gif instead of showing")
    args = ap.parse_args()
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    leg = build_leg()
    print(leg)
    self_checks(leg)

    traj = GaitTrajectory()
    log = simulate(leg, traj)

    err = np.linalg.norm(log["p_des"] - log["p"], axis=1) * 1000
    print(f"Foot tracking error: mean {err.mean():.3f} mm, max {err.max():.3f} mm")
    print(f"Peak joint speed: {np.rad2deg(np.abs(log['qd']).max(axis=0)).round(1)} deg/s")
    jerr = np.abs(log["q"] - log["q_ik"]).max()
    print(f"Max |q_sim - q_IK| = {np.rad2deg(jerr):.3f} deg")

    fig = make_plots(log)
    if args.save:
        fig.savefig("leg_plots.png", dpi=130)
        print("Saved leg_plots.png")
    if not args.no_anim:
        fig_a, anim = make_animation(leg, log, save=args.save)
        if args.save:
            print("Saved leg_animation.gif")
    if not args.save:
        plt.show()


if __name__ == "__main__":
    main()
