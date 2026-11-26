"""
================================================================================
FORMATION OBJECT -- plugs the leader-follower controller into the Crazyflie
stack without modifying a single line of the existing controller/drone/mocap
classes.
================================================================================

HOW IT PLUGS IN
    The existing controller takes the formation object as a parameter and only
    ever calls formation.check_next_step(x, y, z). Any object exposing that
    method works (duck typing), so this class can simply take the place of the
    original formation object.

        formation = LeaderFollowerFormation()   # mission comes from the CONFIG
        c = controller(mocap, formation)        # the existing controller
        c.add_drone_to_list(leader_drone)       # ORDER MATTERS: 1st = LEADER
        c.add_drone_to_list(follower_1)
        c.add_drone_to_list(follower_2)
        ...
        formation.save_log()                    # after landing -> CSV

>>> IMPORTANT: this version returns VELOCITY, not a position waypoint. <<<
    check_next_step(x, y, z) returns (vx, vy, vz) in m/s in the WORLD frame,
    faithful to the single-integrator model x_dot = u used in the simulator.
    That requires ONE line to change in the controller loop:

        # BEFORE (position setpoint):
        wx, wy, wz = self.get_next_waypoints(x_ref, y_ref, z_ref)
        cf.commander.send_position_setpoint(wx, wy, wz, yaw)

        # NOW (velocity setpoint):
        vx, vy, vz = self.get_next_waypoints(x_ref, y_ref, z_ref)
        cf.commander.send_velocity_world_setpoint(vx, vy, vz, 0.0)

    If that line is NOT changed, the velocities are interpreted as positions
    and the drones bunch up near the origin instead of flying the trajectory.

CALL PATTERN
    The controller calls check_next_step once per drone, cycling through the
    drone list. This class stores each position as it arrives and, once every
    drone has reported at least once, evaluates the control law on the full
    swarm state and returns that drone's share of the result.

DEPENDENCIES
    numpy only. MuJoCo is NOT required: the brain module imports it lazily,
    so this runs on the flight computer as is.
================================================================================
"""
import time
import csv

import numpy as np

# SINGLE SOURCE OF TRUTH: the mission defaults come from the simulator's
# CONFIG, so the real flight automatically runs the same mission as the
# simulation (trajectory, centre, altitude, gain). Change them there and both
# worlds follow -- which is what makes the digital-twin comparison valid.
from swarm_leader_follower_realworld import (
    LeaderFollowerSingleIntegrator, cage_bounds,
    N, ALT, TAKEOFF_TIME, GAMMA, REF_MODE, REF_CENTER,
)


class LeaderFollowerFormation:
    """Formation object exposing check_next_step(x, y, z) -> (vx, vy, vz)."""

    def __init__(self, n_drones=N, ref_mode=REF_MODE,
                 alt=ALT, takeoff_time=TAKEOFF_TIME, gamma=GAMMA,
                 ref_center=REF_CENTER, log_path="log_real.csv",
                 safe_box=None):
        self.brain = LeaderFollowerSingleIntegrator(
            n_drones=n_drones, ref_mode=ref_mode, alt=alt,
            takeoff_time=takeoff_time, gamma=gamma, ref_center=ref_center)
        self.n = int(n_drones)
        self.log_path = log_path

        # GEOFENCE: safe box inside the CAGE. A drone outside the box only
        # receives velocity components that bring it back, which prevents a
        # runaway if tracking is lost. By default it is derived from the cage
        # dimensions in the CONFIG (cage_bounds), so the walls drawn in the
        # simulator and the real safety limits come from the same numbers.
        self.safe_box = cage_bounds() if safe_box is None else safe_box

        self._q = np.zeros((self.n, 3))   # latest known position of each drone
        self._rc = np.zeros((self.n, 3))  # last command actually SENT (see below)
        self._seen = [False] * self.n     # has each drone reported yet?
        self._ids = []                    # rigid-body ids, in order of arrival
        self._t0 = None                   # wall-clock reference
        self._rows = []                   # log buffer

        # Announce the active mission: the first line printed during a real
        # flight states what is about to run. If it does not match what you
        # configured, this copy of the brain module is out of date.
        print(f"[formation] leader-follower | trajectory = {ref_mode} | "
              f"centre = {ref_center} | alt = {alt} m | gamma = {gamma} | "
              f"obstacles = {len(self.brain.obstacles)} "
              f"{self.brain.obstacles if self.brain.obstacles else '(none)'}")

    def set_waypoints(self, rb_id, waypoints=None):
        """Called once per drone before the flight. Only used to register the
        order of the rigid-body ids: the FIRST one registered is the LEADER.
        """
        self._index_of(rb_id)

    def _index_of(self, rb_id):
        """Map a motion-capture rigid-body id to a drone index (0 = leader).
        Ids are registered in the order they first appear.
        """
        if rb_id not in self._ids:
            if len(self._ids) >= self.n:
                raise ValueError(f"more rigid bodies than drones (n={self.n})")
            self._ids.append(rb_id)
        return self._ids.index(rb_id)

    def check_next_step(self, rb_id, x, y, z, x_init=0.0, y_init=0.0):
        """Current position [m] of drone `rb_id` -> commanded VELOCITY
        (vx, vy, vz) in m/s, WORLD frame. The caller is responsible for
        converting to the vehicle's own command format (for a Tello: rotate
        into the body frame and scale to the rc range).
        """
        if self._t0 is None:
            self._t0 = time.time()
        t = time.time() - self._t0

        i = self._index_of(rb_id)
        self._q[i] = [x, y, z]
        self._seen[i] = True

        # First round still incomplete: hold still rather than run the
        # consensus law on positions we have not measured yet.
        if not all(self._seen):
            return 0.0, 0.0, 0.0

        # Full swarm state available -> evaluate the law. The result is
        # raw command from the brain; clamp_for_flight() applies the
        # real-flight speed limit before this point.
        u = self.brain.compute_control(t, self._q)

        # last drone of the round just reported -> log one row
        if i == self.n - 1:
            x_ref, _ = self.brain.reference(max(0.0, t - self.brain.takeoff_time))
            ref = x_ref[None, :] + self.brain.H
            self._rows.append([t] + self._q.flatten().tolist() #positions
                              + ref.flatten().tolist() #references
                              + np.asarray(u).flatten().tolist() #commands sent befor conversion
                              + self._rc.flatten().tolist()) #commands actually sent

        v = self._fence(self._q[i], u[i])
        return float(v[0]), float(v[1]), float(v[2])

    def set_sent_command(self, rb_id, c1, c2, c3):
        """Record the command that was ACTUALLY SENT to drone `rb_id`, after
        the conversion from the world-frame velocity (rotation into the body
        frame, scaling to the rc range, rounding to integers).

        The controller calls this right before transmitting, e.g.

            lr, fb, ud = ...                      # after vel_to_rc
            self._formation.set_sent_command(rb_id, lr, fb, ud)
            drone.get_sock().sendto(f"rc {lr} {fb} {ud} 0".encode(), ...)

        Without it the log only holds the velocity the control law WANTED
        (columns v), so a fault in the conversion is indistinguishable from a
        fault in the vehicle. With it, both sides of the conversion are
        recorded and can be compared directly.

        Note: this arrives just after check_next_step returned, so the value
        stored for the last drone of a round is written to the NEXT row. At
        48 Hz that is ~20 ms; at 5 Hz, 200 ms.
        """
        self._rc[self._index_of(rb_id)] = [c1, c2, c3]

    def _fence(self, pos, v):
        """Velocity geofence: if the drone is outside the safe box along an
        axis, zero out the velocity component that would take it further out
        while still allowing the component that brings it back.
        """
        v = np.array(v, dtype=float)
        for a, (lo, hi) in enumerate(self.safe_box):
            if pos[a] < lo and v[a] < 0:        # below the limit, going down
                v[a] = 0.0
            elif pos[a] > hi and v[a] > 0:      # above the limit, going up
                v[a] = 0.0
        return v

    def save_log(self, path=None):
        """Write the flight log, in the SAME CSV format as the simulator, so
        both can be fed to the same analysis scripts.
        """
        path = path or self.log_path
        # x,y,z = measured position | r = reference slot | v = commanded
        # velocity (m/s, world) | c = command actually sent to the vehicle
        # (rc units, body frame: lr, fb, ud), zero if set_sent_command is
        # never called.
        header = (["t"]
                  + [f"{ax}{i+1}" for i in range(self.n) for ax in ("x", "y", "z")]
                  + [f"r{ax}{i+1}" for i in range(self.n) for ax in ("x", "y", "z")]
                  + [f"v{ax}{i+1}" for i in range(self.n) for ax in ("x", "y", "z")]
                  + [f"c{ax}{i+1}" for i in range(self.n) for ax in ("x", "y", "z")])
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(self._rows)
        print(f"[formation] log written to {path} ({len(self._rows)} rounds)")
        return path
