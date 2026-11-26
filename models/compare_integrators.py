"""
================================================================================
SINGLE vs DOUBLE INTEGRATOR -- same formation task, same graph, in MuJoCo.
================================================================================

WHAT IS COMPARED
    Both controllers solve the SAME problem (leader-follower formation on a
    circle, star topology, same gains scale) and differ ONLY in the order of
    the dynamics. Everything else is held fixed, so any difference in the
    plots is caused by the model order and nothing else.

        SINGLE   x_dot = u          controller outputs VELOCITY
        DOUBLE   x_ddot = u         controller outputs ACCELERATION

SIGNAL FLOW (what actually reaches MuJoCo)

    SINGLE INTEGRATOR
        controller IN : t, positions q (N,3)
        controller OUT: velocity u (N,3)
        plant IN      : qvel = u          <- MuJoCo integrates once: x_dot = u

    DOUBLE INTEGRATOR
        controller IN : t, positions q (N,3)   (velocity is an INTERNAL state)
        controller OUT: acceleration a (N,3)
        integrate     : v = v + a*dt           <- the extra integrator
        plant IN      : qvel = v          <- MuJoCo integrates again: x_dot = v

    In both cases the quantity written into MuJoCo is a VELOCITY (qvel), which
    is also what a Crazyflie accepts. The double integrator therefore carries
    one extra state (velocity) and one extra integration.

FAIR COMPARISON
    * Same graph (A, D, L, G, M), same formation H, same trajectory, same
      start, same duration, same speed limit.
    * Gains matched on the dominant pole:
          single: s = -gamma
          double: s^2 + kv*s + kp = 0, with kp = gamma^2 and kv = 2*gamma
                  -> critical damping (kv = 2*sqrt(kp)), double pole at -gamma
      Both therefore have the same nominal response speed; what remains is
      the effect of the ORDER.
    * Both receive the reference POSITION only (no velocity feedforward), so
      neither gets extra information about the trajectory.

METRICS (definitions in formation_error.py)
    shape error    : geometry only -- each drone vs its slot, measured from
                     the actual centre. This is the formation error.
    tracking error : actual centre vs commanded centre (horizontal).

RUN (needs MuJoCo -> use the .venv interpreter):
    python compare_integrators.py

Outputs in results_integrators/: shape_error.png, tracking_error.png,
center_xy.png, metrics.txt and the two CSV logs.
================================================================================
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swarm_leader_follower_realworld as S
import formation_error as fe

OUT = Path(__file__).with_name("results_integrators")
OUT.mkdir(exist_ok=True)

REF_MODE = "circle"
DURATION = 40.0
GAMMA = S.GAMMA


class DoubleIntegratorFormation:
    r"""Second-order version of the same leader-follower law.

    The command is an acceleration::

        a = M^-1 [ -kp (L@E + G@(E - x_ref))  -  kv (L@v + G@v) ]
                      \_____ position _____/      \___ damping __/

    The position part is identical to the single integrator. The damping part
    is what the second order requires: without it the drones would oscillate
    forever.

    Velocity is a STATE here, integrated internally rather than measured, and
    `compute_control` returns that velocity -- so the same ``run_mission`` and
    the same plant interface serve both orders unchanged.

    Parameters
    ----------
    n_drones : int, optional
        Number of drones. Defaults to the configured ``N``.
    gamma : float, optional
        Gain of the equivalent first-order law; the second-order gains are
        derived from it.
    ref_mode : str, optional
        Trajectory name, passed through to the underlying controller.
    ref_center : tuple of float, optional
        Where the mission happens, in world coordinates [m].

    Attributes
    ----------
    kp : float
        Position gain, ``gamma ** 2``.
    kv : float
        Damping gain, ``2 * gamma``. Together these are critical damping
        (``kv = 2*sqrt(kp)``), which places both roots at ``-gamma`` --
        exactly where the first-order law's single root already sits, so the
        two orders respond on the same time scale.
    vel : ndarray, shape (n_drones, 3)
        The extra state: velocity, integrated by `compute_control` [m/s].
    H : ndarray, shape (n_drones, 3)
        Formation offsets, shared with the first-order controller.
    """

    def __init__(self, n_drones=S.N, gamma=GAMMA, ref_mode=REF_MODE,
                 ref_center=S.REF_CENTER):
        # reuse the graph, the formation H and the trajectory of the brain
        self.base = S.LeaderFollowerSingleIntegrator(
            n_drones=n_drones, gamma=gamma, ref_mode=ref_mode,
            ref_center=ref_center)
        self.kp = gamma ** 2               # matched dominant pole
        self.kv = 2.0 * gamma              # critical damping: kv = 2*sqrt(kp)
        self.n = self.base.n
        self.vel = np.zeros((self.n, 3))   # THE EXTRA STATE
        # attributes run_mission expects
        self.H = self.base.H
        self.takeoff_time = self.base.takeoff_time

    def reference(self, t):
        """Target trajectory at time ``t``, known only to the leader.

        Delegated to the first-order controller so that both orders fly
        exactly the same trajectory.

        Parameters
        ----------
        t : float
            Mission time, measured from the end of take-off [s].

        Returns
        -------
        position : ndarray, shape (3,)
            Commanded centre of the formation [m].
        velocity : ndarray, shape (3,)
            Its velocity [m/s]. Zero for a step mission.
        """
        return self.base.reference(t)

    def compute_control(self, t, positions, dt=S.DT):
        """Evaluate the second-order law and integrate it once.

        During take-off the velocity state is driven directly by the vertical
        climb. Afterwards the law computes an acceleration from the position
        and velocity disagreements, and that acceleration is integrated into
        `vel`.

        Parameters
        ----------
        t : float
            Time since the start of the run [s].
        positions : array_like, shape (n, 3)
            Measured positions of all drones, in world coordinates [m].
        dt : float, optional
            Integration step used for ``v += a*dt`` [s]. Defaults to the
            simulation step.

        Returns
        -------
        ndarray, shape (n, 3)
            Commanded velocity [m/s] -- not the acceleration. The plant
            accepts a velocity, so the extra integration happens here.

        Notes
        -----
        The velocity used in the damping term is this controller's own
        integrated state, never a measurement. On a real drone it would have
        to be estimated by differentiating motion capture, which is noisy.

        The result is not saturated: the law returns what it computes. Apply
        `swarm_leader_follower_realworld.clamp_for_flight` on the real-flight
        path only.
        """
        q = np.asarray(positions, dtype=float).reshape(self.n, 3)

        if t < self.takeoff_time:
            # same vertical climb; drive the velocity state directly
            self.vel = self.base._takeoff_velocity(q)
        else:
            b = self.base
            # same collision avoidance as the single integrator: H2 displaces
            # the formation slots away from obstacles and other drones
            H2 = b._avoidance_offset(q)
            E = q.flatten() - (b.H + H2).flatten()
            v = self.vel.flatten()
            x_ref, _ = b.reference(t - self.takeoff_time)

            position = b._L @ E + b._G @ (E - np.tile(x_ref, self.n))
            damping = b._L @ v + b._G @ v
            a = np.linalg.solve(b._M, -self.kp * position - self.kv * damping)

            self.vel = self.vel + a.reshape(self.n, 3) * dt      # integrate

        return self.vel          # no clamp: the law returns what it computes


def run(controller, tag):
    """Fly one mission in MuJoCo and read its log back.

    Parameters
    ----------
    controller : object
        Anything exposing ``reference``, ``compute_control``, ``H`` and
        ``takeoff_time`` -- either the first-order controller or
        `DoubleIntegratorFormation`.
    tag : str
        Short name used for the log file, ``results_integrators/log_<tag>.csv``.

    Returns
    -------
    t : ndarray, shape (T,)
        Time stamps [s].
    P : ndarray, shape (T, N, 3)
        Measured positions [m].
    R : ndarray, shape (T, N, 3)
        Reference slots [m].
    """
    itf = S.MujocoInterface(start_positions=S.ground_start(), use_viewer=False)
    log = OUT / f"log_{tag}.csv"
    S.run_mission(controller, itf, duration=DURATION, log_path=str(log), verbose=False)
    t, P, R, _ = fe.load(log)
    return t, P, R


def main():
    """Fly both orders on the same mission and write the comparison.

    Runs the first-order and the second-order controller back to back with
    matched gains, then writes into ``results_integrators/``:

    - ``shape_error.png``    -- formation error over time, both orders
    - ``tracking_error.png`` -- centre versus commanded centre, both orders
    - ``center_xy.png``      -- path of the formation centre
    - ``metrics.txt``        -- the steady-state and peak figures
    - ``log_single.csv``, ``log_double.csv`` -- the raw logs

    Notes
    -----
    Everything except the order of the dynamics is held fixed, so any
    difference in the plots is caused by the model order and nothing else.
    """
    single = S.LeaderFollowerSingleIntegrator(gamma=GAMMA, ref_mode=REF_MODE,
                                              ref_center=S.REF_CENTER)
    double = DoubleIntegratorFormation(gamma=GAMMA)
    print(f"single: gamma={GAMMA} | double: kp={double.kp:.1f} kv={double.kv:.1f} "
          f"(critical damping, same dominant pole -{GAMMA})")

    runs = {"single": run(single, "single"), "double": run(double, "double")}
    colour = {"single": "steelblue", "double": "darkorange"}

    def curves(key, fn):
        return {k: fn(*runs[k][1:]) for k in runs}

    shape = {k: fe.shape_error(P, R) for k, (t, P, R) in runs.items()}
    track = {k: fe.tracking_error(P, R) for k, (t, P, R) in runs.items()}

    # ---- formation (shape) error -- the main plot -------------------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in runs:
        t = runs[k][0]
        ax.plot(t, shape[k], color=colour[k], lw=2,
                label=f"{k} (steady state {fe.steady_state(shape[k]):.4f} m)")
    ax.axvline(S.TAKEOFF_TIME, color="gray", ls=":", label="end of takeoff")
    ax.set_xlabel("t [s]"); ax.set_ylabel("formation error [m]"); ax.set_ylim(bottom=0)
    ax.set_title("Formation (shape) error: single vs double integrator")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "shape_error.png", dpi=130)

    # ---- tracking error ---------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k in runs:
        ax.plot(runs[k][0], track[k], color=colour[k], lw=2,
                label=f"{k} (steady state {fe.steady_state(track[k]):.4f} m)")
    ax.set_xlabel("t [s]"); ax.set_ylabel("tracking error [m]"); ax.set_ylim(bottom=0)
    ax.set_title("Tracking error (centre vs commanded)")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "tracking_error.png", dpi=130)

    # ---- trajectory of the formation centre -------------------------------
    fig, ax = plt.subplots(figsize=(7, 7))
    t0, P0, R0 = runs["single"]
    ax.plot(*fe.center(R0)[:, :2].T, "k--", lw=1.3, label="commanded")
    for k in runs:
        ax.plot(*fe.center(runs[k][1])[:, :2].T, color=colour[k], lw=2, label=k)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Formation centre"); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "center_xy.png", dpi=130)

    # ---- numbers ----------------------------------------------------------
    lines = [f"SINGLE vs DOUBLE INTEGRATOR  ({REF_MODE}, {DURATION:.0f}s, "
             f"gamma={GAMMA}, kp={double.kp:.1f}, kv={double.kv:.1f})", "=" * 62]
    for k in runs:
        lines += [f"[{k} integrator]",
                  f"  formation (shape) error, steady state: {fe.steady_state(shape[k]):.4f} m",
                  f"  formation (shape) error, peak        : {shape[k].max():.4f} m",
                  f"  tracking error, steady state         : {fe.steady_state(track[k]):.4f} m", ""]
    txt = "\n".join(lines)
    (OUT / "metrics.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"figures + metrics.txt in: {OUT}")


if __name__ == "__main__":
    main()
