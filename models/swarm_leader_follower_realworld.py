r"""
================================================================================
LEADER-FOLLOWER FORMATION CONTROL (single integrator, N drones)
Digital twin: the SAME control law runs in MuJoCo and on real Crazyflies.
================================================================================

--------------------------------------------------------------------------------
THE MODEL
--------------------------------------------------------------------------------
Every drone is a SINGLE INTEGRATOR: the commanded velocity IS the state
derivative, so what we compute is exactly what we send to the vehicle.

        x_dot_i = u_i           x_i in R^3 [m],  u_i in R^3 [m/s]

--------------------------------------------------------------------------------
THE CONTROL LAW  (Ren 2007, Eq. 6 -- "robust" protocol)
--------------------------------------------------------------------------------
Formation offsets are removed first, which turns FORMATION KEEPING into a plain
CONSENSUS problem on the virtual state E:

        E_i = x_i - H_i                     H_i = drone i's slot in the shape

If every E_i agrees on one value, the drones sit exactly in the desired shape.
The law that drives them there, written per drone (this is what the matrices
below expand to):

        u_i = -gamma * [  SUM_j a_ij (E_i - E_j)  +  g_i (E_i - x_ref)  ]
                          \_______________________/   \________________/
                            agreement with neighbours   only the LEADER
                            (a_ij = 1 if i listens j)   has g_i = 1

and in stacked matrix form (what the code actually evaluates):

        u = M^-1 [ -gamma ( L @ E  +  G @ (E - 1 (x) x_ref) ) ]

        A : adjacency      A[i,j] = 1  <=>  drone i listens to drone j
        D : in-degree      D = diag(A @ 1)      (how many each one listens to)
        L : Laplacian      L = D - A            (the "agreement" operator)
        G : leader pin     G = diag(1,0,...,0)  (only drone 0 knows x_ref)
        M : normaliser     M = D + G            (averages multiple neighbours)

Each matrix is inflated by np.kron(., I3) so the same network acts on x, y, z
independently. Call describe() to print all of them for the current setup.

--------------------------------------------------------------------------------
TWO SCHEMES (the centralised vs decentralised comparison)
--------------------------------------------------------------------------------
  scheme="leader"      directed graph + leader pin. Only drone 0 knows the
                       reference, so the GROUP FOLLOWS the commanded trajectory.
  scheme="leaderless"  undirected graph, NO leader pin, nobody knows x_ref.
                       The group forms the shape and settles at the AVERAGE of
                       the initial positions -- it CANNOT be steered.

--------------------------------------------------------------------------------
TWO FLIGHT PHASES
--------------------------------------------------------------------------------
  PHASE 1  (t <  takeoff_time): climb straight up to `alt`, no formation yet.
  PHASE 2  (t >= takeoff_time): consensus law above, plus virtual-obstacle
                                avoidance and drone-drone repulsion.

--------------------------------------------------------------------------------
FILE LAYOUT
--------------------------------------------------------------------------------
  1. CONFIG + LeaderFollowerSingleIntegrator -> the BRAIN. Pure numpy, no
     MuJoCo. This is the ONLY part the real flight uses (through
     friend_formation_adapter.py).
  2. run_mission / MujocoInterface / replay / compare -> simulator tooling,
     needed on this PC only. MuJoCo is imported lazily, so the brain can be
     imported on a machine that has no MuJoCo installed.

The CONFIG below is the SINGLE SOURCE OF TRUTH for both worlds: the adapter
imports N, ALT, TAKEOFF_TIME, GAMMA, REF_MODE and REF_CENTER from here, so
changing a value here changes the simulation AND the real flight.

--------------------------------------------------------------------------------
COMMAND LINE (simulation on this PC)
--------------------------------------------------------------------------------
    python swarm_leader_follower_realworld.py sim            # uses REF_MODE
    python swarm_leader_follower_realworld.py sim circle
    python swarm_leader_follower_realworld.py sim sine
    python swarm_leader_follower_realworld.py twin           # mirror a real log
    python swarm_leader_follower_realworld.py replay         # watch a real log
    python swarm_leader_follower_realworld.py compare        # sim vs real plots
================================================================================
"""

import sys
import math
import time
import csv
from pathlib import Path

import numpy as np

# ============================================================================
# CONFIG -- shared by BOTH worlds (simulation and real flight).
# For the digital twin to be meaningful these values must be identical on
# both sides; the adapter imports them from this module.
# ============================================================================
N = 3                   # number of drones
DT = 0.05                   # simulation loop step [s]  (20 Hz)
DURATION = 60.0             # mission duration [s]
GAMMA = 1.0                 # consensus gain. On the real flight the loop runs
                            # at 5 Hz, and gamma * 0.2 s must stay below ~1 or
                            # the command flips sign every cycle (jitter).
ALT = 0.6                   # flight altitude [m]
FORMATION = 0.35            # formation scale [m]  (triangle side = 2 * this)
# SAFETY LIMIT FOR REAL FLIGHT ONLY. The consensus law does NOT use it: the
# law outputs whatever velocity the error calls for, and that is what the
# simulation flies, so the results measure the law and nothing else. Apply it
# on the real-flight path only (clamp_for_flight below), where a runaway
# command is dangerous. Keep it below what the vehicle can actually reach
# (measured Tello: 0.54 m/s at rc 100).
FLIGHT_SPEED_LIMIT = 0.20   # [m/s], real flight only
TAKEOFF_TIME = 3.0          # duration of phase 1 (vertical climb) [s]
REF_MODE = "square2"         # "hover" | "circle" | "sine"
REF_CENTER = (0.0, 0.4)     # where the mission happens in WORLD coordinates
# SQUARE trajectory: the formation travels from corner to corner and WAITS at
# each corner. The pause lets the followers catch up before the next leg, so
# the formation starts each side already closed instead of still deformed.
# The follower settles with time constant 1/gamma, so use
#     SQUARE_DWELL >= 4 / gamma
SQUARE_SIDE = 0.70          # side of the square [m]
SQUARE_SPEED = 0.10         # travel speed along a side [m/s]
SQUARE_DWELL = 12.0         # pause at each corner [s]


CIRCLE_RADIUS = 0.35        # circle radius [m]. The formation needs
                            # CIRCLE_RADIUS + 2*FORMATION/sqrt(3) of free space
                            # around REF_CENTER -- check it against the cage.

# VIRTUAL obstacles: they exist only in software. MuJoCo draws them and the
# REAL drones avoid them too, even though nothing physical is in the cage.
# WORLD coordinates (x, y) [m] -- the same numbers MuJoCo draws.
OBSTACLES = [(0.8, 0.40), (-0.8, 0.40)]
#OBSTACLES = []              # empty = no obstacles (clean sim/real comparison)
OBST_RADIUS = 0.15          # trunk radius [m]

# COLLISION AVOIDANCE.
# Obstacles and the OTHER DRONES are treated the same way: one single list
# per drone. Each drone reacts only to the NEAREST item inside its detection
# shell, and the reaction is a DISPLACEMENT of its formation slot (the matrix
# H2), which is then fed into the consensus law.
DETECT_RADIUS = 0.60        # detection shell [m]: outside it, H2 = 0
AVOID_SHIFT = 0.30          # largest slot displacement [m] (at contact)
K_TAN = 0.8                 # sideways share: steers around the obstacle
                            # instead of stalling head-on against it

# FLIGHT CAGE -- the real enclosure, reproduced in the simulator so that what
# is seen on screen matches what happens in the lab. Size in metres, centred
# on the origin of the motion-capture frame, floor at z = 0:
#     x in [-CAGE_X/2, +CAGE_X/2],  y in [-CAGE_Y/2, +CAGE_Y/2],  z in [0, CAGE_Z]
CAGE_X, CAGE_Y, CAGE_Z = 4.0, 4.0, 2.0
CAGE_MARGIN = 0.30          # keep the drones this far from the walls [m]

# Model path, RELATIVE to this file -> works on any PC that copies the tree.
_ROOT = Path(__file__).resolve().parents[1]            # repository root
DRONE_XML = _ROOT / "assets" / "bitcraze_crazyflie_2" / "cf2.xml"
DRONE_BODY = "cf2"          # body name inside cf2.xml

LOG_MUJOCO = Path(__file__).with_name("log_mujoco.csv")
LOG_REAL = _ROOT / "experiments" / "logs" / "RUN_3_plant_output_SQUARE.csv"


def cage_bounds(margin=CAGE_MARGIN):
    """Safe flight box inside the cage.

    This is what the real-flight geofence uses, so the simulated walls and
    the real safety limits are derived from the SAME cage dimensions.

    Parameters
    ----------
    margin : float, optional
        Clearance kept from every wall [m].

    Returns
    -------
    tuple of tuple of float
        ``((xlo, xhi), (ylo, yhi), (zlo, zhi))`` [m].
    """
    return ((-CAGE_X / 2 + margin, CAGE_X / 2 - margin),
            (-CAGE_Y / 2 + margin, CAGE_Y / 2 - margin),
            (margin, CAGE_Z - margin))


def mission_fits(ctrl, trajectory_radius=0.6, margin=CAGE_MARGIN):
    """Check that the whole formation stays inside the cage along the circle.

    Run this before flying: it sweeps the circular trajectory and takes the
    worst case over all drones and all angles.

    Parameters
    ----------
    ctrl : LeaderFollowerSingleIntegrator
        Controller whose centre ``(cx, cy)`` and offsets ``H`` are checked.
    trajectory_radius : float, optional
        Radius of the circle the centre follows [m].
    margin : float, optional
        Clearance kept from every wall [m].

    Returns
    -------
    fits : bool
        True when the formation never leaves the safe box.
    clearance : float
        Smallest distance to a wall over the whole sweep [m]. Negative means
        the formation would leave the cage.
    """
    (xlo, xhi), (ylo, yhi), _ = cage_bounds(margin)
    ang = np.linspace(0, 2 * np.pi, 360)
    centres = np.stack([ctrl.cx + trajectory_radius * np.cos(ang),
                        ctrl.cy + trajectory_radius * np.sin(ang)], axis=1)
    pts = centres[:, None, :] + ctrl.H[None, :, :2]         # (360,N,2)
    clearance = min(pts[..., 0].min() - xlo, xhi - pts[..., 0].max(),
                    pts[..., 1].min() - ylo, yhi - pts[..., 1].max())
    return clearance > 0, float(clearance)


# ============================================================================
# 1) THE BRAIN -- the control law
# ============================================================================
class LeaderFollowerSingleIntegrator:
    """Leader-follower formation control for single integrators.

    Each drone obeys ``x_dot = u``: the law commands a VELOCITY and the drone
    reaches it instantly, which is the model the consensus theory is written
    for. Only the leader is given the reference; the followers reach it
    through the leader alone.

    The same object serves the simulator and the real flight::

        ctrl = LeaderFollowerSingleIntegrator()
        u = ctrl.compute_control(t, positions)

    Parameters
    ----------
    n_drones : int, optional
        Number of drones.
    gamma : float, optional
        Control gain. Larger means smaller error and higher commanded speed,
        in exact proportion.
    alt : float, optional
        Flight altitude [m].
    formation_scale : float, optional
        Half the triangle side [m].
    ref_mode : {'hover', 'circle', 'square', 'square2'}, optional
        Which trajectory the leader follows.
    ref_center : tuple of float, optional
        Where the mission happens, in world coordinates [m].

    Attributes
    ----------
    H : ndarray, shape (n, 3)
        Formation offsets from the centre [m], balanced so the mean is zero.
    takeoff_time : float
        Duration of the vertical climb before the consensus law takes over [s].

    See Also
    --------
    describe : Print the graph matrices (A, D, L, G, M) and the offsets H.
    clamp_for_flight : Safety limit, for the real-flight path only.
    """

    def __init__(self, n_drones=N, gamma=GAMMA, alt=ALT,
                 formation_scale=FORMATION,
                 takeoff_time=TAKEOFF_TIME, ref_mode=REF_MODE,
                 obstacles=None, ref_center=(0.0, 0.0), scheme="leader"):
        self.n = int(n_drones)
        self.gamma = float(gamma)
        self.alt = float(alt)
        self.takeoff_time = float(takeoff_time)
        self.ref_mode = ref_mode
        self.scheme = scheme            # "leader" | "leaderless"

        # Where the mission happens in the world. The origin of the motion
        # capture frame is rarely the useful centre of the cage, so the whole
        # mission can be shifted with ref_center.
        self.cx, self.cy = float(ref_center[0]), float(ref_center[1])

        # Obstacles are always in WORLD coordinates -- the same ones MuJoCo
        # draws, otherwise the green cylinder sits somewhere and the drones
        # dodge somewhere else.
        self.obstacles = list(OBSTACLES if obstacles is None else obstacles)

        self.H = self._build_formation(formation_scale)
        self._build_graph()

    # ---------------------------------------------------------- the geometry
    def _build_formation(self, scale):
        """Formation offsets H: row i is where drone i sits RELATIVE to the
        formation centre.

        For N = 3 this is an EQUILATERAL triangle, deliberately balanced so
        that mean(H) = [0,0,0]. That identity matters: it makes the leader's
        reference x_ref exactly the CENTRE of the formation, so commanding
        the centre and commanding the leader are the same thing.

            f = half-width in x,  R = circumradius,  side = 2f

                         drone 0  (leader, front)
                            /\\
                           /  \\            H_0 = ( 0, +R  )
                          /    \\           H_1 = (-f, -R/2)
                 drone 1 /______\\ drone 2  H_2 = (+f, -R/2)
        """
        f = float(scale)
        if self.n == 3:
            R = 2.0 * f / math.sqrt(3.0)
            H = np.array([[0.0, R, 0.0],               # drone 0 = LEADER
                          [-f, -R / 2.0, 0.0],         # drone 1 (back-left)
                          [f, -R / 2.0, 0.0]])         # drone 2 (back-right)
        else:                                          # generic diamond
            H = np.array([[0.0, f, 0], [-f, 0, 0],
                          [f, 0, 0], [0, -f, 0]])[:self.n]
        # Enforce mean(H) = 0 so that x_ref IS the centre of the formation.
        # For N = 3 the equilateral triangle is already balanced; for a single
        # drone this makes H = 0, i.e. the drone follows x_ref itself.
        return H - H.mean(axis=0)

    # ------------------------------------------------------- the graph/math
    def _build_graph(self):
        """Build the matrices of the control law.

        A[i,j] = 1 means "drone i listens to drone j". Edit A to change the
        network. As written it is a STAR: both followers listen to the leader.
        For a CHAIN (drone 2 follows drone 1) the last row becomes [0,1,0].
        """
        if self.n == 3:
            A = np.array([[0, 0, 0],      # drone 0 (LEADER) listens to nobody
                          [1, 0, 0],      # drone 1 listens to the leader
                          [1, 0, 0]],     # drone 2 listens to the leader
                         dtype=float)     #             -> STAR topology
        else:                             # generic star for other N
            A = np.zeros((self.n, self.n))
            A[1:, 0] = 1.0

        D = np.diag(A.sum(axis=1))                    # in-degree
        G = np.diag([1.0] + [0.0] * (self.n - 1))     # only drone 0 sees x_ref
        L = D - A                                     # Laplacian
        M = D + G                                     # normaliser

        # Keep the small (N,N) versions for describe() / inspection ...
        self.A, self.D, self.G_mat, self.L_mat, self.M_mat = A, D, G, L, M

        # ... and the (3N,3N) versions the law actually multiplies. The
        # Kronecker product with I3 replicates the network on x, y and z.
        I3 = np.eye(3)
        self._L = np.kron(L, I3)
        self._G = np.kron(G, I3)
        self._M = np.kron(M, I3)

        # Undirected version used by the "leaderless" scheme: same edges but
        # in both directions, and no leader pin. Average consensus.
        A_sym = ((A + A.T) > 0).astype(float)
        self.A_sym = A_sym
        self._L_sym = np.kron(np.diag(A_sym.sum(axis=1)) - A_sym, I3)

    def describe(self):
        """Print the matrices and the resulting per-drone equations.
        Handy for the report and for checking the topology before a flight.
        """
        np.set_printoptions(precision=2, suppress=True)
        print(f"scheme = {self.scheme} | gamma = {self.gamma} | N = {self.n}")
        print(f"\nA (who listens to whom)\n{self.A.astype(int)}")
        print(f"\nD (in-degree)\n{self.D.astype(int)}")
        print(f"\nL = D - A (Laplacian)\n{self.L_mat.astype(int)}")
        print(f"\nG (leader pin)\n{self.G_mat.astype(int)}")
        print(f"\nM = D + G (normaliser)\n{self.M_mat.astype(int)}")
        print(f"\nH (formation offsets, one row per drone)\n{self.H}")
        print("\nper-drone control law:")
        for i in range(self.n):
            terms = [f"(E{i} - E{j})" for j in range(self.n) if self.A[i, j]]
            if self.scheme != "leaderless" and self.G_mat[i, i]:
                terms.append(f"(E{i} - x_ref)")
            body = " + ".join(terms) if terms else "0"
            print(f"  u{i} = -gamma * [ {body} ]")

    # ------------------------------------------------------------------ API
    def compute_control(self, t, positions):
        """Evaluate the control law. Main entry point.

        Below ``takeoff_time`` the drones climb straight up; afterwards the
        consensus law takes over.

        Parameters
        ----------
        t : float
            Time since the mission started [s].
        positions : array_like, shape (n, 3)
            Current position of each drone [m], in WORLD coordinates --
            motion capture in flight, or the simulator.

        Returns
        -------
        ndarray, shape (n, 3)
            Commanded velocity of each drone [m/s], world coordinates.

        Notes
        -----
        The result is NOT saturated: the law returns exactly what it
        computes, which is what the reported measurements are taken from.
        For real flight pass it through `clamp_for_flight` first. On a
        Crazyflie the command goes out as
        ``send_velocity_world_setpoint(vx, vy, vz, 0)``.
        """
        q = np.asarray(positions, dtype=float).reshape(self.n, 3)
        if t < self.takeoff_time:
            u = self._takeoff_velocity(q)                            # phase 1
        else:
            u = self._consensus_velocity(t - self.takeoff_time, q)   # phase 2
        return u

    def reference(self, t):
        """Target trajectory at time ``t``, known ONLY to the leader.

        Parameters
        ----------
        t : float
            Mission time, measured from the end of take-off [s].

        Returns
        -------
        position : ndarray, shape (3,)
            Commanded centre of the formation [m]. Because ``mean(H) = 0``,
            commanding the centre and commanding the leader are the same
            thing.
        velocity : ndarray, shape (3,)
            Its velocity [m/s]. Zero for ``hover``, and zero for ``square2``
            between the jumps, since a step reference stands still.

        Raises
        ------
        ValueError
            If ``ref_mode`` is not one of the supported names.
        """
        if self.ref_mode == "hover":
            return np.array([self.cx, self.cy, self.alt]), np.zeros(3)

        if self.ref_mode == "circle":
            R, w = CIRCLE_RADIUS, 1.0           # radius [m], rate [rad/s]
            x = self.cx + R * math.cos(w * t)
            y = self.cy + R * math.sin(w * t)
            vx = -R * w * math.sin(w * t)
            vy = R * w * math.cos(w * t)
            return np.array([x, y, self.alt]), np.array([vx, vy, 0.0])

        if self.ref_mode == "sine":
            # Stay put until the formation has closed (SETTLE), then sweep
            # side to side along x. Peak speed is AMP*w.
            SETTLE, AMP, w = 4.0, 0.6, 0.5
            if t < SETTLE:
                return np.array([self.cx, self.cy, self.alt]), np.zeros(3)
            tt = t - SETTLE
            x = self.cx + AMP * math.sin(w * tt)
            vx = AMP * w * math.cos(w * tt)
            return np.array([x, self.cy, self.alt]), np.array([vx, 0.0, 0.0])

        if self.ref_mode == "square":
            # Corner to corner at constant speed, going round and round.
            h = SQUARE_SIDE / 2.0
            corners = [(self.cx - h, self.cy - h), (self.cx + h, self.cy - h),
                       (self.cx + h, self.cy + h), (self.cx - h, self.cy + h)]
            travel = SQUARE_SIDE / SQUARE_SPEED          # time to cross a side
            leg = travel + SQUARE_DWELL
            k = int(t // leg) % 4                        # which side we are on
            s = t - (t // leg) * leg                     # time inside this leg
            a = np.array(corners[k])
            b = np.array(corners[(k + 1) % 4])

            if s < travel:                               # moving to the corner
                pos, vel = a + (s / travel) * (b - a), (b - a) / travel
            else:                                        # waiting at the corner
                pos, vel = b, np.zeros(2)
            return (np.array([pos[0], pos[1], self.alt]),
                    np.array([vel[0], vel[1], 0.0]))

        if self.ref_mode == "square2":
            # Same four corners, but the reference NEVER travels along the
            # edges: it simply appears at the next corner every SQUARE_DWELL
            # seconds. The formation has to cross the side on its own, so
            # each leg is a step response instead of a tracking task.
            #
            #   position |     ____        ____
            #            |____|    |______|            (steps, no ramp)
            #            velocity is ZERO throughout
            h = SQUARE_SIDE / 2.0
            corners = [(self.cx - h, self.cy - h), (self.cx + h, self.cy - h),
                       (self.cx + h, self.cy + h), (self.cx - h, self.cy + h)]
            k = int(t // SQUARE_DWELL) % 4
            return (np.array([corners[k][0], corners[k][1], self.alt]),
                    np.zeros(3))

        raise ValueError("ref_mode must be 'hover', 'circle', 'sine', "
                         "'square' or 'square2'")

    # -------------------------------------------------------- internal parts
    def _takeoff_velocity(self, q):
        """Phase 1: climb straight to ``alt`` and hover.

        Vertical axis only, so the drones keep their horizontal positions and
        cannot collide during the climb.

        Parameters
        ----------
        q : ndarray, shape (n, 3)
            Current positions [m].

        Returns
        -------
        ndarray, shape (n, 3)
            Commanded velocity, non-zero on z only [m/s].
        """
        u = np.zeros((self.n, 3))
        u[:, 2] = self.gamma * (self.alt - q[:, 2])
        return u

    def _consensus_velocity(self, t, q):
        """PHASE 2: the consensus law (see the module docstring).

        Works on the flattened 3N vector because the matrices are (3N,3N).

            H_total = H + H2                    H2 = collision avoidance
            E       = x - H_total               remove the formation offsets
            L @ E   = agreement with neighbours
            G @ (E - x_ref)                     leader term (leader only)
            u       = M^-1 [ -gamma (L@E + G@(E - x_ref)) ]

        Avoidance enters through H2, so it is the CONSENSUS that carries the
        drones away from obstacles -- the whole network sees the deviation
        instead of one drone fighting the law with an extra velocity term.

        Parameters
        ----------
        t : float
            Mission time, measured from the end of take-off [s].
        q : ndarray, shape (n, 3)
            Current positions [m].

        Returns
        -------
        ndarray, shape (n, 3)
            Commanded velocity [m/s].

        Notes
        -----
        Under ``scheme='leaderless'`` the reference is dropped entirely and
        the group settles at the average of its initial positions: it agrees
        on the shape, but nobody knows the trajectory, so it cannot follow
        one.
        """
        H2 = self._avoidance_offset(q)              # collision avoidance
        E = q.flatten() - (self.H + H2).flatten()

        if self.scheme == "leaderless":
            # Undirected consensus, no reference at all: the group agrees on
            # the shape and settles at the average of the initial positions.
            # Nobody knows the trajectory, so the group cannot follow it.
            return (-self.gamma * (self._L_sym @ E)).reshape(self.n, 3)

        # --- leader-follower (default): the group tracks the trajectory ---
        x_ref, v_ref = self.reference(t)
        agreement = self._L @ E                            # neighbours
        leader = self._G @ (E - np.tile(x_ref, self.n))    # leader only
        rhs = self._G@np.tile(v_ref, self.n)-self.gamma * (agreement + leader)
        return np.linalg.solve(self._M, rhs).reshape(self.n, 3)

    def _avoidance_offset(self, q):
        """H2: how far each drone's formation slot is displaced to avoid a
        collision. Returns (N,3) in METRES; it is added to H before the
        consensus law runs, so the whole network sees the deviation.

        How it works:
          * obstacles and the OTHER DRONES go into ONE list -- moving and
            static obstacles are not distinguished;
          * each drone reacts only to the NEAREST item inside its detection
            shell;
          * the reaction has a RADIAL part (push away) and a SIDEWAYS part
            (steer around, which is what avoids a head-on deadlock);
          * the magnitude decays exponentially with distance and is exactly
            zero at the edge of the shell.

        With no obstacle inside any shell this returns zero, so the formation
        is exactly H -- which is the expected situation in free flight.

        Parameters
        ----------
        q : ndarray, shape (n, 3)
            Current positions [m].

        Returns
        -------
        ndarray, shape (n, 3)
            Displacement to add to ``H`` [m]. At contact the magnitude is
            ``AVOID_SHIFT * sqrt(1 + K_TAN**2)``, at ``arctan(K_TAN)`` from
            straight away.

        Notes
        -----
        Obstacle positions are constants in the configuration -- there is no
        sensor on board, and the "detection radius" is a software threshold
        rather than a sensing range. This demonstrates the *reaction*, not
        the perception: with a real sensor only this input would change,
        while the displacement and the control law stay as they are.
        """
        H2 = np.zeros((self.n, 3))
        edge = math.exp(-DETECT_RADIUS)          # strength at the shell border

        for i in range(self.n):
            # ONE list of obstacles, each as (x, y, radius): the trees, then
            # the other drones (a drone is a point, so radius 0).
            obstacles = [(ox, oy, OBST_RADIUS) for (ox, oy) in self.obstacles]
            obstacles += [(q[j, 0], q[j, 1], 0.0)
                          for j in range(self.n) if j != i]
            if not obstacles:
                continue

            obstacles = np.array(obstacles)
            offset = q[i, :2] - obstacles[:, :2]                  # vectors away
            dist = np.linalg.norm(offset, axis=1) - obstacles[:, 2]

            k = dist.argmin()                    # react to the NEAREST one only
            if dist[k] >= DETECT_RADIUS:
                continue                         # nothing close -> H2 stays 0

            # strength: 1 at contact, 0 at the edge of the detection shell
            strength = (math.exp(-max(dist[k], 0.0)) - edge) / (1.0 - edge)

            away = offset[k] / (np.linalg.norm(offset[k]) + 1e-9)  # push away
            around = np.array([-away[1], away[0]])   # 90 deg: steer around it
            H2[i, :2] = AVOID_SHIFT * strength * (away + K_TAN * around)
        return H2


def clamp_for_flight(u, limit=FLIGHT_SPEED_LIMIT):
    """Safety limit for REAL FLIGHT ONLY: saturate the speed of each drone.

    The direction is preserved, so the commanded heading does not change --
    only the magnitude is cut.

    This is deliberately NOT part of the control law. The law returns the
    velocity the consensus computes; a real vehicle then refuses to exceed
    what is safe. Call this in the flight adapter, just before sending the
    command to the radio.

    Parameters
    ----------
    u : array_like, shape (n, 3)
        Commanded velocity from the law [m/s].
    limit : float, optional
        Maximum speed per drone [m/s].

    Returns
    -------
    ndarray, shape (n, 3)
        The same command, with any speed above ``limit`` scaled back.

    Notes
    -----
    The simulation never calls this. A limited command is cut back before it
    reaches the drone, so what flies would no longer be what the law
    computed, and the reported numbers would measure the saturation rather
    than the control law.
    """
    u = np.asarray(u, dtype=float).reshape(-1, 3)
    s = np.linalg.norm(u, axis=1, keepdims=True)
    return np.where(s > limit, u * limit / np.maximum(s, 1e-12), u)


# ============================================================================
# 2) SIMULATION LOOP (this PC only; the real flight uses the adapter instead)
# ============================================================================
def run_mission(controller, interface, duration=DURATION, dt=DT,
                log_path="log.csv", verbose=True):
    """Run the mission in the simulator and write the CSV log.

    Each step reads the positions, evaluates the law and writes the result
    back::

        q = interface.read_positions()          (n, 3) [m]
        u = controller.compute_control(t, q)    (n, 3) [m/s]
        interface.send_velocities(u)

    Parameters
    ----------
    controller : object
        The brain. Anything exposing ``compute_control``, ``reference``,
        ``H``, ``n`` and ``takeoff_time`` -- either order works.
    interface : MujocoInterface
        The simulated body.
    duration : float, optional
        Length of the run [s].
    dt : float, optional
        Step [s].
    log_path : str, optional
        Where to write the CSV.
    verbose : bool, optional
        Print when the consensus phase starts.

    Notes
    -----
    The CSV holds, per step: the time, the measured positions, the reference
    slot of each drone (``x_ref + H_i``) and the commanded velocity -- enough
    to plot measured against reference and commanded against achieved speed.
    `formation_error.load` reads this format.

    The reference slot is computed here, outside the controller, purely for
    evaluation. Only the leader is ever given the reference; for a follower
    that column is where it *should* end up, never an input.
    """
    n = controller.n
    rows, t = [], 0.0
    announced = False
    interface.takeoff()
    try:
        while interface.running() and t < duration:
            q = np.asarray(interface.read_positions(), dtype=float).reshape(n, 3)
            u = controller.compute_control(t, q)
            interface.send_velocities(u)

            if verbose and t >= controller.takeoff_time and not announced:
                print("[phase 2] consensus active -> closing the formation")
                announced = True

            x_ref, _ = controller.reference(max(0.0, t - controller.takeoff_time))
            ref = x_ref[None, :] + controller.H                      # (N,3)
            rows.append([t] + q.flatten().tolist() + ref.flatten().tolist()
                        + np.asarray(u).flatten().tolist())

            # On-screen markers: RED = commanded centre, BLUE = actual centre.
            # The gap between the two spheres is the tracking error, live.
            interface.show_reference(x_ref)
            interface.show_center(q.mean(axis=0))

            interface.tick(dt)
            t += dt
    except KeyboardInterrupt:
        print("\nMission interrupted (Ctrl+C).")
    finally:
        try:
            interface.send_velocities(np.zeros((n, 3)))     # stop everything
        except Exception:
            pass
        interface.land()

    header = (["t"]
              + [f"{ax}{i+1}" for i in range(n) for ax in ("x", "y", "z")]
              + [f"r{ax}{i+1}" for i in range(n) for ax in ("x", "y", "z")]
              + [f"v{ax}{i+1}" for i in range(n) for ax in ("x", "y", "z")])
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"Log written to {log_path}  ({len(rows)} steps)")
    arr = np.array(rows) if rows else np.zeros((0, 1 + 9 * n))
    return arr[:, 0], arr[:, 1:1 + 3 * n]


# ============================================================================
# MuJoCo tooling (this PC only; imported lazily so the brain works without it)
# ============================================================================
def _build_mujoco_world(start_positions):
    """Build the simulated world. The scene itself (ground, cage, obstacles,
    markers, drone models) lives in model/mujoco_scene.py; this function only
    passes the configuration above to it.
    """
    from model.mujoco_scene import build_world
    return build_world(start_positions,
                       drone_xml=DRONE_XML,
                       drone_body=DRONE_BODY,
                       timestep=DT,
                       cage_size=(CAGE_X, CAGE_Y, CAGE_Z),
                       altitude=ALT,
                       obstacles=OBSTACLES,
                       obstacle_radius=OBST_RADIUS)


def ground_start(n=N):
    """Starting positions on the ground, ordered like the formation slots.

    Leader in the centre, drone 1 left, drone 2 right, so that nobody has to
    cross anybody else's path when the formation closes.

    Parameters
    ----------
    n : int, optional
        Number of drones.

    Returns
    -------
    ndarray, shape (n, 3)
        Positions [m], lined up along the floor just below the cage centre.
    """
    if n == 3:
        xs = [0.0, -0.5, 0.5]
    else:
        xs = [(i - (n - 1) / 2) * 0.5 for i in range(n)]
    return np.array([[x, -0.6, 0.05] for x in xs])


class MujocoInterface:
    """The simulated body: MuJoCo plays the role of the drones.

    The commanded velocity is written straight into ``data.qvel``, which
    makes each drone exactly the single integrator ``x_dot = u``. Gravity is
    off and the attitude is locked, so none of MuJoCo's dynamics is used --
    what it provides here is the scene, the state and the rendering.

    In the real flight this role is played by the Crazyflie stack through
    ``friend_formation_adapter.py``, which exposes the same methods.

    Parameters
    ----------
    start_positions : array_like, shape (n, 3), optional
        Where the drones start [m]. Defaults to `ground_start`.
    use_viewer : bool, optional
        Open the interactive viewer. Pass False for headless runs, such as
        when rendering figures.
    ref0 : array_like, shape (3,), optional
        Initial position of the red reference marker [m], so it does not
        flash at the origin on the first frame.
    """

    def __init__(self, start_positions=None, use_viewer=True, ref0=None):
        start = ground_start() if start_positions is None else np.asarray(start_positions)
        (self.mj, self.model, self.data,
         self.qpos_idx, self.qvel_idx) = _build_mujoco_world(start)
        self.ref_mocap_id = self._mocap_id("ref_marker")          # RED sphere
        self.center_mocap_id = self._mocap_id("center_marker")    # BLUE sphere

        # Place the markers BEFORE the viewer opens, otherwise they appear at
        # the default position and visibly teleport on the first step.
        self.show_center(start.mean(axis=0))
        if ref0 is not None:
            self.show_reference(ref0)

        self.viewer = None
        if use_viewer:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            time.sleep(1.0)

    def _mocap_id(self, name):
        b = self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_BODY, name)
        return int(self.model.body_mocapid[b]) if b >= 0 else -1

    def read_positions(self):
        """Current positions -- the simulator's stand-in for motion capture.

        Returns
        -------
        ndarray, shape (n, 3)
            Position of each drone [m], world coordinates.
        """
        return np.array([self.data.qpos[i:i + 3] for i in self.qpos_idx])

    def send_velocities(self, v):
        """Apply the commanded velocities: ``qvel = u``.

        This single line is what makes the simulated drone an exact single
        integrator. Angular velocity is forced to zero, so the drones never
        rotate.

        Parameters
        ----------
        v : array_like, shape (n, 3)
            Commanded velocity of each drone [m/s], world coordinates.
        """
        v = np.asarray(v).reshape(-1, 3)
        for i, vi in enumerate(self.qvel_idx):
            self.data.qvel[vi:vi + 3] = v[i]
            self.data.qvel[vi + 3:vi + 6] = 0.0        # no rotation

    def show_reference(self, pos):
        """RED sphere = commanded centre (what the formation chases)."""
        if self.ref_mocap_id >= 0:
            self.data.mocap_pos[self.ref_mocap_id] = pos

    def show_center(self, pos):
        """BLUE sphere = actual centre of the formation."""
        if self.center_mocap_id >= 0:
            self.data.mocap_pos[self.center_mocap_id] = pos

    def show(self, positions, ref=None):
        """REPLAY: teleport the drones to RECORDED positions (no physics)."""
        positions = np.asarray(positions).reshape(-1, 3)
        for i, idx in enumerate(self.qpos_idx):
            self.data.qpos[idx:idx + 3] = positions[i]
        self.show_center(positions.mean(axis=0))
        self.show_reference(positions.mean(axis=0) if ref is None else ref)
        self.mj.mj_forward(self.model, self.data)
        if self.viewer:
            self.viewer.sync()

    def takeoff(self):
        """Arm the vehicles. A no-op here; kept so the real-flight adapter
        can expose the same interface.
        """
        pass                          # nothing to arm in simulation

    def tick(self, dt):
        """Advance the simulation by one step.

        Parameters
        ----------
        dt : float
            Wall-clock pause used to keep the viewer close to real time [s].
            Ignored when running headless.
        """
        self.mj.mj_step(self.model, self.data)
        if self.viewer:
            self.viewer.sync()
            time.sleep(dt)

    def running(self):
        """Whether the run should continue.

        Returns
        -------
        bool
            False once the user closes the viewer. Always True when running
            headless, so the loop ends on its own duration instead.
        """
        return self.viewer is None or self.viewer.is_running()

    def land(self):
        """Close the viewer. The real-flight adapter lands the drones here."""
        if self.viewer:
            self.viewer.close()


# ============================================================================
# COMMAND-LINE MODES
# ============================================================================
def run_twin_sim(mode=REF_MODE, real_log=LOG_REAL):
    """Mirror simulation of a real flight: start the simulated drones at the
    SAME initial positions as the recorded flight and run for the SAME
    duration. Both worlds then perform the same motion, so what remains in the
    comparison is the real physics (inertia, motion capture noise, radio
    latency) -- which is the object of the study.
    """
    d = np.genfromtxt(real_log, delimiter=",", names=True)
    t = np.atleast_1d(d["t"])
    start = np.array([[np.atleast_1d(d[f"x{i+1}"])[0],
                       np.atleast_1d(d[f"y{i+1}"])[0],
                       np.atleast_1d(d[f"z{i+1}"])[0]] for i in range(N)])
    print(f"[TWIN] start = real positions from {real_log} | "
          f"duration = {t[-1]:.1f}s | trajectory = {mode}")
    ctrl = LeaderFollowerSingleIntegrator(ref_mode=mode, ref_center=REF_CENTER)
    run_mission(ctrl, MujocoInterface(start_positions=start,
                                      ref0=ctrl.reference(0.0)[0]),
                duration=float(t[-1]) + DT, log_path=LOG_MUJOCO)


def replay(csv_path=LOG_REAL):
    """Watch a recorded flight in MuJoCo (no physics, just playback)."""
    d = np.genfromtxt(csv_path, delimiter=",", names=True)
    P = np.stack([np.column_stack([np.atleast_1d(d[f"x{i+1}"]),
                                   np.atleast_1d(d[f"y{i+1}"]),
                                   np.atleast_1d(d[f"z{i+1}"])])
                  for i in range(N)], axis=1)
    # RED marker = commanded centre, if the log carries the reference columns
    C = None
    if "rx1" in (d.dtype.names or ()):
        C = np.stack([np.column_stack([np.atleast_1d(d[f"r{a}{i+1}"])
                                       for a in ("x", "y", "z")])
                      for i in range(N)], axis=1).mean(axis=1)
    print(f"[REPLAY] {csv_path} ({len(P)} frames)")
    sim = MujocoInterface(start_positions=P[0], ref0=None if C is None else C[0])
    for k in range(len(P)):
        if not sim.running():
            break
        sim.show(P[k], ref=None if C is None else C[k])
        time.sleep(DT)
    sim.land()


def compare(f_sim=LOG_MUJOCO, f_real=LOG_REAL):
    """Overlay simulation and real flight (plot_logs.py, two-file mode)."""
    import subprocess
    subprocess.run([sys.executable, str(Path(__file__).with_name("plot_logs.py")),
                    str(f_sim), str(f_real)])


def main():
    """Command-line entry point.

    Takes a mode and a trajectory, in any order and both optional::

        python swarm_leader_follower_realworld.py sim square2
        python swarm_leader_follower_realworld.py circle
        python swarm_leader_follower_realworld.py compare

    Modes
    -----
    sim
        Fly the mission in MuJoCo and write the log. The default.
    twin
        Mirror a recorded real flight: same start, same duration.
    replay
        Play a recorded log back through the viewer, without physics.
    compare
        Plot a simulated log against a real one.

    Trajectories are ``hover``, ``circle``, ``sine``, ``square`` and
    ``square2``; anything omitted falls back to the configuration above.
    """
    MODES = ("sim", "twin", "replay", "compare")
    REFS = ("hover", "circle", "sine", "square", "square2")
    # Arguments are accepted in ANY order: "sim circle", "circle sim", just
    # "circle" (assumes sim) or just "sim" (uses REF_MODE from the config).
    args = sys.argv[1:]
    mode = next((a for a in args if a in MODES), "sim")
    ref = next((a for a in args if a in REFS), REF_MODE)
    bad = [a for a in args if a not in MODES and a not in REFS]
    if bad:
        print(f"ignored argument: {bad} -- valid: {MODES} and {REFS}")

    print(f"[main] mode = {mode}  |  trajectory = {ref}")
    if mode == "sim":
        ctrl = LeaderFollowerSingleIntegrator(ref_mode=ref, ref_center=REF_CENTER)
        run_mission(ctrl, MujocoInterface(ref0=ctrl.reference(0.0)[0]),
                    log_path=LOG_MUJOCO)
    elif mode == "twin":
        run_twin_sim(ref)
    elif mode == "replay":
        replay()
    elif mode == "compare":
        compare()


if __name__ == "__main__":
    main()
