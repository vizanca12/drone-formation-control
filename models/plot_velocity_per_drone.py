"""
One figure PER DRONE: commanded velocity vs the velocity the drone actually
reached, split into x, y and z, in the REAL flight and in MuJoCo.

Layout of each figure (6 panels):

                   REAL flight            MuJoCo
        vx     commanded vs flown    commanded vs flown
        vy     commanded vs flown    commanded vs flown
        vz     commanded vs flown    commanded vs flown

The commanded curve comes straight from the log (the v columns, i.e. what the
control law sent). The flown curve is the derivative of the measured position.

In MuJoCo the two curves lie on top of each other, because the simulator IS a
perfect single integrator: qvel = u. Any gap in the real panels is therefore
the sim-to-real gap -- exactly what the digital twin is meant to measure.

Each panel title shows the GAIN: the least-squares slope of flown against
commanded on that axis. 1.00 means the vehicle executes what it is told;
below 1 it is slower, above 1 it overshoots, near 0 it ignores the command.

Run:
    python plot_velocity_per_drone.py                       # default logs
    python plot_velocity_per_drone.py real.csv sim.csv
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import formation_error as fe
from swarm_leader_follower_realworld import N

AXES = ["vx [m/s]", "vy [m/s]", "vz [m/s]"]


def gain(cmd, flown, min_cmd=0.02):
    """Least-squares slope of flown vs commanded: flown ~ gain * commanded."""
    m = np.abs(cmd) > min_cmd
    if m.sum() < 3:
        return np.nan
    return float(np.dot(cmd[m], flown[m]) / np.dot(cmd[m], cmd[m]))


def panel(ax, t, cmd, flown, ylabel, title):
    ax.plot(t, cmd, color="tab:blue", lw=2.0, label="commanded")
    ax.plot(t, flown, color="tab:red", lw=1.5, ls="--", label="flown")
    ax.axhline(0, color="gray", lw=0.6, alpha=0.5)
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def plot_xy(i, worlds):
    """XY path of drone i: commanded (its reference slot) vs actually flown.
    This is the circle seen from above, one world per column.
    """
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
    fig.suptitle(f"drone {i+1} - commanded vs flown path (XY)",
                 fontsize=13, fontweight="bold")

    for col, w in enumerate(worlds):
        a, P, R = ax[col], w["P"], w["R"]
        a.plot(R[:, i, 0], R[:, i, 1], color="tab:blue", lw=2, ls="--",
               label="commanded")
        a.plot(P[:, i, 0], P[:, i, 1], color="tab:red", lw=1.6, label="flown")
        a.plot(P[0, i, 0], P[0, i, 1], "o", color="tab:red", ms=7)   # start
        err = np.linalg.norm(P[:, i, :2] - R[:, i, :2], axis=1)
        a.set_title(f"{w['label']} ({w['stem']})\n"
                    f"mean error = {err.mean():.3f} m", fontsize=10)
        a.set_xlabel("x [m]"); a.set_ylabel("y [m]")
        a.set_aspect("equal"); a.grid(True, alpha=0.3)
    ax[0].legend(loc="upper right", fontsize=9)
    fig.tight_layout()


def plot_mujoco_all(world):
    """The three drones of ONE world, side by side in a single image: each
    panel is a drone, showing the slot it was commanded to fly and the path
    it actually flew.
    """
    fig, ax = plt.subplots(1, N, figsize=(5 * N, 5.5), sharex=True, sharey=True)
    fig.suptitle(f"{world['label']} ({world['stem']}) - the {N} drones "
                 "following the trajectory", fontsize=13, fontweight="bold")

    P, R = world["P"], world["R"]
    for i, a in enumerate(np.atleast_1d(ax)):
        a.plot(R[:, i, 0], R[:, i, 1], color="tab:blue", lw=2, ls="--",
               label="commanded")
        a.plot(P[:, i, 0], P[:, i, 1], color="tab:red", lw=1.6, label="flown")
        a.plot(P[0, i, 0], P[0, i, 1], "o", color="tab:red", ms=7)   # start
        err = np.linalg.norm(P[:, i, :2] - R[:, i, :2], axis=1)
        a.set_title(f"drone {i+1}  ", fontsize=10)
        a.set_xlabel("x [m]")
        a.set_aspect("equal")
        a.grid(True, alpha=0.3)
    np.atleast_1d(ax)[0].set_ylabel("y [m]")
    np.atleast_1d(ax)[0].legend(loc="upper right", fontsize=9)
    fig.tight_layout()


def plot_mujoco_overlay(world):
    """The same three drones, but all in ONE set of axes, one colour each.
    Dashed is the slot each drone was commanded to fly, solid is the path it
    actually flew. Overlaying them shows the formation as a whole: the three
    paths keep the same shape, offset from one another by H.
    """
    colours = ["tab:blue", "tab:orange", "tab:green"]
    P, R = world["P"], world["R"]

    fig, ax = plt.subplots(figsize=(7.5, 7))
    fig.suptitle(f"{world['label']} ({world['stem']}) - the {N} drones "
                 "on one plot", fontsize=13, fontweight="bold")

    for i in range(N):
        c = colours[i % len(colours)]
        ax.plot(R[:, i, 0], R[:, i, 1], color=c, lw=1.5, ls="--", alpha=0.55)
        ax.plot(P[:, i, 0], P[:, i, 1], color=c, lw=1.8,
                label=f"drone {i+1}")
        ax.plot(P[0, i, 0], P[0, i, 1], "o", color=c, ms=7)      # start

    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("solid = flown,  dashed = commanded", fontsize=10)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()


def main():
    args = sys.argv[1:]
    real_path = args[0] if args else "log_mujoco.csv"
    sim_path = args[1] if len(args) > 1 else "RUN_6_plant_output_SQUARE.csv"

    worlds = []
    for label, path in [("MuJoCo", real_path), ("REAL", sim_path)]:
        t, P, R, V = fe.load(path)
        worlds.append(dict(label=label, stem=Path(path).stem, t=t,
                           P=P, R=R, V=V, F=fe.achieved_velocity(t, P)))

    # ---- the same numbers as a table, for the terminal ------------------
    print("=" * 64)
    print(" GAIN = flown / commanded (least-squares slope per axis)")
    print(" 1.00 = the vehicle executes the command exactly")
    print(" < 1  = slower than commanded    ~0 = command ignored")
    print("=" * 64)
    print(f"{'':>8}" + "".join(f"{w['label'] + ' ' + w['stem']:^27}" for w in worlds))
    print(f"{'':>8}" + "".join(f"{'vx':>8}{'vy':>9}{'vz':>10}" for _ in worlds))
    print("-" * 64)
    for i in range(N):
        row = f"drone{i+1:<3}"
        for w in worlds:
            row += "".join(f"{gain(w['V'][:, i, k], w['F'][:, i, k]):>8.2f} "
                           for k in range(3))
        print(row)
    print("=" * 64)

    for i in range(N):
        # ---- velocity: vx, vy, vz over time ---------------------------
        fig, ax = plt.subplots(3, 2, figsize=(13, 9), sharex="col")
        fig.suptitle(f"drone {i+1} - commanded vs flown velocity",
                     fontsize=13, fontweight="bold")
        for col, w in enumerate(worlds):
            for row in range(3):                      # x, y, z
                cmd, flown = w["V"][:, i, row], w["F"][:, i, row]
                head = f"{w['label']} ({w['stem']})\n" if row == 0 else ""
                panel(ax[row, col], w["t"], cmd, flown, AXES[row],
                      f"{head}gain = {gain(cmd, flown):.2f}")
            ax[2, col].set_xlabel("Time [s]")
        ax[0, 0].legend(loc="upper right", fontsize=8)
        fig.tight_layout()

        # ---- the circle itself, seen from above ------------------------
        plot_xy(i, worlds)

    # ---- the three drones of the MuJoCo run: side by side, then overlaid --
    plot_mujoco_all(worlds[0])
    plot_mujoco_overlay(worlds[0])

    plt.show()


if __name__ == "__main__":
    main()
