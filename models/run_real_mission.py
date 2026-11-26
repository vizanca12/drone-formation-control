"""
================================================================================
REAL FLIGHT -- runs the leader-follower controller on the Crazyflies WITHOUT
modifying any of the existing classes (controller, formation, drone, mocap).
================================================================================
WHY THIS WORKS: the existing controller receives the formation object as a
PARAMETER, `c = controller(mocap, formation)`, and only calls
formation.check_next_step(x, y, z) on it. Any object exposing that method is
accepted (duck typing), so this script simply assembles the existing pieces
with LeaderFollowerFormation in place of the original formation object. The
original class stays untouched and can still be used as before.

WHAT TO FILL IN: only build_system() below, using the same lines the normal
main uses to create the motion capture object and the drones.

RUN (on the flight computer):   python run_real_mission.py
Produces log_real.csv, in the same format as the simulator log, so both can be
fed to compare_sim_real.py / plot_logs.py.
================================================================================
"""
import time

from friend_formation_adapter import LeaderFollowerFormation

# SINGLE SOURCE OF TRUTH: the mission parameters come from the simulator
# CONFIG, so the real flight and the simulation always run the SAME mission --
# which is what makes the digital-twin comparison valid. Do not redefine them
# here: change them in swarm_leader_follower_realworld.py and both sides follow.
from swarm_leader_follower_realworld import REF_MODE, REF_CENTER, GAMMA

# Flight duration is the one setting specific to the real flight.
MISSION_TIME = 40.0            # seconds of flight after the hover phase


def build_system(formation):
    """>>> TODO: paste here the creation of the mocap/controller/drones,
    EXACTLY as in the normal main -- the existing classes, unchanged. <<<

    Example (adjust imports, names and URIs to the project):

        from controller import controller
        from mocap import Mocap
        from drone import Drone

        mocap = Mocap(...)
        c = controller(mocap, formation)     # <- the formation object goes HERE
        c.add_drone_to_list(Drone(uri_leader, rb_id_leader))   # 1st = LEADER !!
        c.add_drone_to_list(Drone(uri_follower_1, rb_id_f1))
        c.add_drone_to_list(Drone(uri_follower_2, rb_id_f2))
        return c
    """
    raise NotImplementedError("fill in build_system() with the existing classes")


def main():
    # The formation object: leader-follower law, obstacle avoidance and the
    # flight log used for the sim-vs-real comparison.
    formation = LeaderFollowerFormation(ref_mode=REF_MODE,
                                        ref_center=REF_CENTER,
                                        gamma=GAMMA)

    c = build_system(formation)

    # ---- the normal controller sequence: same methods, same order ----------
    c.establish_connection()
    c.setup_kalman()
    c.setup_yaw()
    c.start_sensor_loop()          # motion capture -> extpos, background thread
    c.arm_drones()
    try:
        c.hoover_cycle()           # the existing takeoff
        t_end = time.time() + MISSION_TIME
        while time.time() < t_end:
            c.controller_cycle()   # each cycle queries the formation object
    finally:                       # always land, even on Ctrl+C or an error
        c.landing_cycle()
        c.drone_notify_stop()
        c.stop_sensor_loop()
        c.drone_close_connection()
        formation.save_log()       # -> log_real.csv


if __name__ == "__main__":
    main()
