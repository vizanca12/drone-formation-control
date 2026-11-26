r"""
================================================================================
LEADER-FOLLOWER FORMATION -- DOUBLE INTEGRATOR, MuJoCo only.
================================================================================
Simplified companion to swarm_leader_follower_realworld.py. That file has to
serve two worlds (simulator and real drones); this one only ever runs in
MuJoCo, so everything related to real flight is gone.

--------------------------------------------------------------------------------
THE MODEL
--------------------------------------------------------------------------------
Each drone is a DOUBLE integrator: the control commands ACCELERATION, and the
drone has a velocity of its own, so it carries inertia and can overshoot.

        x_dot = v            position changes with velocity
        v_dot = u            the control law sets the acceleration

Compare with the single integrator, where x_dot = u directly.

--------------------------------------------------------------------------------
THE CONTROL LAW
--------------------------------------------------------------------------------
The formation is encoded as offsets H subtracted from the positions, which
turns formation keeping into consensus on the virtual state E = x - H. The
second order needs TWO terms: a spring on position and a damper on velocity.

        u = M^-1 [ -kp (L@E + G@(E - x_ref))  -  kv (L@v + G@(v - v_ref)) ]
                      \______ spring ______/       \______ damper _______/

        A : who listens to whom       L : Laplacian, L = D - A
        D : how many each listens to  G : leader pin (only drone 0 knows x_ref)
        M : normaliser, M = D + G

Picking kv = 2*sqrt(kp) gives critical damping: the fastest approach that
does not oscillate.

RUN:
    python swarm_double_integrator.py            # opens the MuJoCo viewer
    python swarm_double_integrator.py circle
    python swarm_double_integrator.py square
    python swarm_double_integrator.py square2   # steps, no travel along the edges
================================================================================
"""

import sys
import math
import time
import csv
from pathlib import Path

import numpy as np

from model.mujoco_scene import build_world

# ============================================================================
# CONFIG
# ============================================================================
N = 3                       # number of drones
DT = 0.02                   # simulation step [s]
DURATION = 60.0             # how long to fly [s]

KP = 1.0                    # position gain (the spring)
KV = 2.0 * math.sqrt(KP)    # velocity gain (the damper) -> critical damping

ALT = 0.6                   # flight altitude [m]
FORMATION = 0.35            # formation scale [m] (triangle side = 2 * this)
MAX_ACCEL = 1.0             # limit on the commanded acceleration [m/s^2]
TAKEOFF_TIME = 3.0          # time spent climbing before the formation starts

REF_MODE = "square2"        # "hover" | "circle" | "square" | "square2"
REF_CENTER = (0.0, 0.4)     # where the mission happens, in world coordinates
CIRCLE_RADIUS = 0.35        # circle radius [m]
CIRCLE_RATE = 0.3           # circle angular speed [rad/s]
SQUARE_SIDE = 0.70          # square side [m]
SQUARE_SPEED = 0.10         # speed along a side [m/s]
SQUARE_DWELL = 12.0         # pause at each corner [s]

# Virtual obstacles (x, y) [m]. Place them just OUTSIDE the path the drones
# sweep, so they graze the formation without sitting on top of it. The drones
# reach CIRCLE_RADIUS + 0.35 = 0.70 m from the centre, and the obstacle
# surface starts at |x| - OBST_RADIUS, so anything closer than 0.85 puts the
# formation slot inside the obstacle and a collision follows.
OBSTACLES = [(0.8, 0.40), (-0.8, 0.40)]
#OBSTACLES = []
OBST_RADIUS = 0.15          # obstacle radius [m]
DETECT_RADIUS = 0.60        # a drone reacts to obstacles closer than this
AVOID_SHIFT = 0.30          # how far the formation slot is displaced [m]
K_TAN = 0.8                 # sideways share: steer around instead of stalling

CAGE = (4.0, 4.0, 2.0)      # flight cage, drawn in the simulator [m]

DRONE_XML = Path(__file__).resolve().parents[1] / "assets" / \
            "bitcraze_crazyflie_2" / "cf2.xml"
DRONE_BODY = "cf2"
LOG_PATH = Path(__file__).with_name("log_double_integrator.csv")


# ============================================================================
# THE CONTROL LAW
# ============================================================================
class DoubleIntegratorFormation:
    """Leader-follower formation control for double integrators.

    Each drone obeys ``v_dot = u``: the law commands an ACCELERATION, and the
    velocity is a state of its own, so the vehicle carries inertia and can
    overshoot.

    Parameters
    ----------
    n_drones : int, optional
        Number of drones.
    kp : float, optional
        Position gain.
    kv : float, optional
        Damping gain. ``kv = 2*sqrt(kp)`` is critical damping: the fastest
        response that never overshoots.
    ref_mode : {'hover', 'circle', 'square', 'square2'}, optional
        Which trajectory the leader follows.

    Attributes
    ----------
    vel : ndarray, shape (n_drones, 3)
        The extra state: velocity, integrated by `compute_velocity` [m/s].
    H : ndarray, shape (n_drones, 3)
        Formation offsets from the centre [m].
    L, G, M : ndarray, shape (3*n, 3*n)
        Matrices of the law, each expanded onto x, y and z: the Laplacian
        ``D - A``, the pinning matrix, and the normaliser ``D + G``.

    See Also
    --------
    compare_integrators.DoubleIntegratorFormation : The variant used for the
        single-versus-double study, which reuses the first-order controller's
        graph and trajectory instead of rebuilding them.
    """

    def __init__(self, n_drones=N, kp=KP, kv=KV, ref_mode=REF_MODE):
        self.n = n_drones
        self.kp, self.kv = kp, kv
        self.ref_mode = ref_mode
        self.cx, self.cy = REF_CENTER
        self.vel = np.zeros((self.n, 3))     # velocity STATE (the extra state)

        self.H = self._formation()
        self._build_graph()

    def _formation(self):
        """Build H: where each drone sits relative to the centre.

        An equilateral triangle, balanced so that the mean offset is zero,
        which makes the reference coincide with the centre of the formation.

        Returns
        -------
        ndarray, shape (n, 3)
            Offsets from the formation centre [m], drone 0 in front.
        """
        f = FORMATION
        R = 2.0 * f / math.sqrt(3.0)
        H = np.array([[0.0, R, 0.0],           # drone 0 = LEADER, in front
                      [-f, -R / 2.0, 0.0],     # drone 1, back left
                      [f, -R / 2.0, 0.0]])     # drone 2, back right
        return (H - H.mean(axis=0))[:self.n]

    def _build_graph(self):
        """Build the matrices of the law from who listens to whom.

        ``A[i, j] = 1`` means drone i listens to drone j. As written this is a
        star: both followers listen to the leader, and only the leader is
        given the reference. Each matrix is expanded onto x, y and z with a
        Kronecker product against the identity.

        Sets `L` (Laplacian ``D - A``), `G` (pinning) and `M` (normaliser
        ``D + G``).
        """
        A = np.zeros((self.n, self.n))
        A[1:, 0] = 1.0                                  # everyone hears drone 0
        D = np.diag(A.sum(axis=1))                      # in-degree
        G = np.diag([1.0] + [0.0] * (self.n - 1))       # only drone 0 sees x_ref

        I3 = np.eye(3)                    # the same network on x, y and z
        self.L = np.kron(D - A, I3)
        self.G = np.kron(G, I3)
        self.M = np.kron(D + G, I3)

    def reference(self, t):
        """Target trajectory at time ``t``, known only to the leader.

        Parameters
        ----------
        t : float
            Mission time, measured from the end of take-off [s].

        Returns
        -------
        position : ndarray, shape (3,)
            Commanded centre of the formation [m].
        velocity : ndarray, shape (3,)
            Its velocity [m/s]. Zero while a step reference stands still.

        Raises
        ------
        ValueError
            If ``ref_mode`` is not one of the supported names.
        """
        if self.ref_mode == "hover":
            return np.array([self.cx, self.cy, ALT]), np.zeros(3)

        if self.ref_mode == "circle":
            R, w = CIRCLE_RADIUS, CIRCLE_RATE
            return (np.array([self.cx + R * math.cos(w * t),
                              self.cy + R * math.sin(w * t), ALT]),
                    np.array([-R * w * math.sin(w * t),
                              R * w * math.cos(w * t), 0.0]))

        if self.ref_mode == "square":
            # corner to corner at constant speed, pausing at every corner
            h = SQUARE_SIDE / 2.0
            corners = [(self.cx - h, self.cy - h), (self.cx + h, self.cy - h),
                       (self.cx + h, self.cy + h), (self.cx - h, self.cy + h)]
            travel = SQUARE_SIDE / SQUARE_SPEED
            leg = travel + SQUARE_DWELL
            k = int(t // leg) % 4
            s = t - (t // leg) * leg
            a, b = np.array(corners[k]), np.array(corners[(k + 1) % 4])
            if s < travel:                                    # moving
                pos, vel = a + (s / travel) * (b - a), (b - a) / travel
            else:                                             # waiting
                pos, vel = b, np.zeros(2)
            return (np.array([pos[0], pos[1], ALT]),
                    np.array([vel[0], vel[1], 0.0]))

        if self.ref_mode == "square2":
            # Same corners, but the reference NEVER travels along the edges:
            # it simply appears at the next corner every SQUARE_DWELL seconds.
            # The formation has to cross the side on its own, so each leg is
            # a step response. The reference velocity is zero throughout.
            h = SQUARE_SIDE / 2.0
            corners = [(self.cx - h, self.cy - h), (self.cx + h, self.cy - h),
                       (self.cx + h, self.cy + h), (self.cx - h, self.cy + h)]
            k = int(t // SQUARE_DWELL) % 4
            return (np.array([corners[k][0], corners[k][1], ALT]), np.zeros(3))

        raise ValueError("ref_mode must be 'hover', 'circle', 'square' "
                         "or 'square2'")

    def avoidance(self, q):
        """Displacement of each formation slot away from the nearest hazard.

        Obstacles and the other drones go into ONE list, and a drone reacts
        only to the **nearest** item inside its detection shell. The slot is
        pushed radially away and partly sideways, so the formation flows
        around an obstacle instead of stopping in front of it.

        The strength is a rescaled exponential, one on contact and zero at
        the detection radius::

            s(d) = (exp(-d) - exp(-r_det)) / (1 - exp(-r_det))

        Parameters
        ----------
        q : ndarray, shape (n, 3)
            Current drone positions [m].

        Returns
        -------
        ndarray, shape (n, 3)
            Offset to add to ``H`` [m]. All zeros when nothing is close.

        Notes
        -----
        The obstacle positions are constants in the configuration -- there is
        no sensor on board. This demonstrates the *reaction*, not the
        perception: with a real sensor only this input would change.
        """
        H2 = np.zeros((self.n, 3))
        edge = math.exp(-DETECT_RADIUS)      # strength at the shell boundary

        for i in range(self.n):
            items = [(ox, oy, OBST_RADIUS) for (ox, oy) in OBSTACLES]
            items += [(q[j, 0], q[j, 1], 0.0) for j in range(self.n) if j != i]
            if not items:
                continue

            items = np.array(items)
            offset = q[i, :2] - items[:, :2]                 # vectors away
            dist = np.linalg.norm(offset, axis=1) - items[:, 2]

            k = dist.argmin()                                # the nearest one
            if dist[k] >= DETECT_RADIUS:
                continue

            strength = (math.exp(-max(dist[k], 0.0)) - edge) / (1.0 - edge)
            away = offset[k] / (np.linalg.norm(offset[k]) + 1e-9)
            around = np.array([-away[1], away[0]])           # 90 deg sideways
            H2[i, :2] = AVOID_SHIFT * strength * (away + K_TAN * around)
        return H2

    def compute_velocity(self, t, positions, dt=DT):
        """Evaluate the law and integrate it once. Main entry point.

        Below ``TAKEOFF_TIME`` the drones simply climb. Afterwards the law
        produces an acceleration from the position and velocity
        disagreements; that acceleration is bounded and then integrated into
        the velocity state -- and that extra integration IS the double
        integrator.

        Parameters
        ----------
        t : float
            Time since the start of the run [s].
        positions : array_like, shape (n, 3)
            Measured positions, world coordinates [m].
        dt : float, optional
            Integration step used for ``v += a*dt`` [s].

        Returns
        -------
        ndarray, shape (n, 3)
            Velocity to write into the simulator [m/s] -- not the
            acceleration, because the plant accepts a velocity.

        Notes
        -----
        Unlike the variant in ``compare_integrators``, this one feeds the
        reference velocity forward inside the damping term and saturates the
        acceleration at ``MAX_ACCEL``.
        """
        q = np.asarray(positions, dtype=float).reshape(self.n, 3)

        if t < TAKEOFF_TIME:
            # climb straight up, vertical axis only
            self.vel = np.zeros((self.n, 3))
            self.vel[:, 2] = KP * (ALT - q[:, 2])
            return self.vel

        # --- the consensus law ------------------------------------------
        E = q.flatten() - (self.H + self.avoidance(q)).flatten()
        v = self.vel.flatten()
        x_ref, v_ref = self.reference(t - TAKEOFF_TIME)

        spring = self.L @ E + self.G @ (E - np.tile(x_ref, self.n))
        damper = self.L @ v + self.G @ (v - np.tile(v_ref, self.n))
        a = np.linalg.solve(self.M, -self.kp * spring - self.kv * damper)
        a = a.reshape(self.n, 3)

        # keep the acceleration bounded, without changing its direction
        norm = np.linalg.norm(a, axis=1, keepdims=True)
        a = np.where(norm > MAX_ACCEL,
                     a * MAX_ACCEL / np.maximum(norm, 1e-12), a)

        self.vel = self.vel + a * dt          # <- the extra integration
        return self.vel


# ============================================================================
# THE SIMULATION
# ============================================================================
def ground_start(n=N):
    """Starting positions on the floor, before take-off.

    The drones are lined up in the order of the formation slots, so that
    nobody has to cross anybody else's path when the triangle closes.

    Parameters
    ----------
    n : int, optional
        Number of drones.

    Returns
    -------
    ndarray, shape (n, 3)
        Positions [m], all just above the floor.
    """
    xs = [0.0, -0.5, 0.5][:n]
    return np.array([[x, -0.6, 0.05] for x in xs])


def run(controller, duration=DURATION, viewer=True):
    """Fly the mission in MuJoCo and write the log.

    Parameters
    ----------
    controller : DoubleIntegratorFormation
        The controller to fly.
    duration : float, optional
        Length of the run [s].
    viewer : bool, optional
        Open the interactive viewer. Pass False for a headless run.

    Notes
    -----
    Writes ``LOG_PATH`` as CSV, with one row per step: the time, the measured
    positions, the reference slot of each drone and the commanded velocity.
    The format matches the one `formation_error.load` expects.
    """
    start = ground_start(controller.n)
    mj, model, data, qpos_idx, qvel_idx = build_world(
        start, drone_xml=DRONE_XML, drone_body=DRONE_BODY, timestep=DT,
        cage_size=CAGE, altitude=ALT, obstacles=OBSTACLES,
        obstacle_radius=OBST_RADIUS)

    def mocap_id(name):
        b = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
        return int(model.body_mocapid[b]) if b >= 0 else -1

    red, blue = mocap_id("ref_marker"), mocap_id("center_marker")

    window = None
    if viewer:
        import mujoco.viewer
        window = mujoco.viewer.launch_passive(model, data)
        time.sleep(1.0)

    rows, t = [], 0.0
    try:
        while t < duration and (window is None or window.is_running()):
            q = np.array([data.qpos[i:i + 3] for i in qpos_idx])
            v = controller.compute_velocity(t, q)

            for i, idx in enumerate(qvel_idx):       # write the velocity
                data.qvel[idx:idx + 3] = v[i]
                data.qvel[idx + 3:idx + 6] = 0.0

            x_ref, _ = controller.reference(max(0.0, t - TAKEOFF_TIME))
            data.mocap_pos[red] = x_ref              # commanded centre
            data.mocap_pos[blue] = q.mean(axis=0)    # actual centre

            ref = x_ref[None, :] + controller.H
            rows.append([t] + q.flatten().tolist() + ref.flatten().tolist()
                        + v.flatten().tolist())

            mj.mj_step(model, data)
            if window:
                window.sync()
                time.sleep(DT)
            t += DT
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        if window:
            window.close()

    n = controller.n
    header = (["t"]
              + [f"{ax}{i+1}" for i in range(n) for ax in ("x", "y", "z")]
              + [f"r{ax}{i+1}" for i in range(n) for ax in ("x", "y", "z")]
              + [f"v{ax}{i+1}" for i in range(n) for ax in ("x", "y", "z")])
    with open(LOG_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"log written to {LOG_PATH} ({len(rows)} steps)")


def main():
    """Command-line entry point.

    Takes the trajectory name as an optional first argument, otherwise uses
    the configured ``REF_MODE``::

        python swarm_double_integrator.py square2
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else REF_MODE
    print(f"double integrator | trajectory = {mode} | "
          f"kp = {KP} kv = {KV:.2f} | {N} drones")
    run(DoubleIntegratorFormation(ref_mode=mode))


if __name__ == "__main__":
    main()
