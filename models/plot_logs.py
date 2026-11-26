"""
================================================================================
FIGURES from a mission CSV. Works for the simulation and the real flight
(both write the same format).
================================================================================
ONE FILE -> four figures:
    (1) formation CENTRE (x, y, z): measured vs reference
    (2) EACH DRONE       (x, y, z): measured vs its reference slot
    (3) ERRORS: shape and tracking (definitions in formation_error.py)
    (4) VELOCITY: commanded vs actually flown

TWO FILES -> simulation vs real flight (same mission only!).

Run:
    python plot_logs.py log_mujoco.csv
    python plot_logs.py log_real.csv
    python plot_logs.py log_mujoco.csv log_real.csv

This file only DRAWS. Every metric comes from formation_error.py, which is
also what compare_schemes.py and compare_sim_real.py use, so all the numbers
in the report are computed the same way.
================================================================================
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import formation_error as fe
from swarm_leader_follower_realworld import N

AX_POS = ["x [m]", "y [m]", "z [m]"]
AX_VEL = ["vx [m/s]", "vy [m/s]", "vz [m/s]"]
LABELS = [f"drone{i+1}" for i in range(N)]


def _stack_plot(t, title, ylabels, draw):
    """Three stacked axes sharing the time axis (x, y, z) -- used by most
    figures here. `draw(axis, k)` fills axis number k.
    """
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(11, 8))
    fig.suptitle(title)
    for k, a in enumerate(ax):
        draw(a, k)
        a.set_ylabel(ylabels[k])
        a.grid(True, alpha=0.25)
    ax[0].legend(loc="upper right", fontsize=9)
    ax[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    return ax


def plot_one(t, P, R, V, name):
    c = fe.center(P)                                      # measured centre
    c_ref = fe.center(R) if R is not None else None       # commanded centre

    # ---- (1) formation centre: measured vs reference ----------------------
    def centre_axis(a, k):
        colour = ["red", "green", "blue"][k]
        a.plot(t, c[:, k], color=colour, label="measured centre")
        if c_ref is not None:
            a.plot(t, c_ref[:, k], "--", color=colour, alpha=0.9, label="reference")
    _stack_plot(t, f"{name} - formation centre: measured vs reference",
                AX_POS, centre_axis)

    # ---- (2) each drone: measured vs its reference slot -------------------
    def drone_axis(a, k):
        for i in range(N):
            line, = a.plot(t, P[:, i, k], label=LABELS[i])
            if R is not None:
                a.plot(t, R[:, i, k], "--", color=line.get_color(), alpha=0.9)
    _stack_plot(t, f"{name} - each drone: measured (solid) vs reference (dashed)",
                AX_POS, drone_axis)

    # ---- (3) errors -------------------------------------------------------
    # Both curves are drawn through their upper envelope, so an oscillating
    # error reads as one clean line. Definitions: formation_error.py
    fig, a = plt.subplots(figsize=(11, 5))
    shape = fe.shape_error(P, R)
    a.plot(t, shape, color="darkred", linewidth=0.8, alpha=0.2)
    a.plot(*fe.upper_envelope(t, shape), color="darkred", linewidth=2.5,
           label=f"shape error (steady state {fe.steady_state(shape):.3f} m)")
    if R is not None:
        track = fe.tracking_error(P, R)
        a.plot(*fe.upper_envelope(t, track), color="purple", linewidth=2.5,
               label=f"tracking error (steady state {fe.steady_state(track):.3f} m)")
    a.set_xlabel("Time [s]"); a.set_ylabel("error [m]")
    a.set_title(f"{name} - formation errors  |  0 = perfect")
    a.grid(True, alpha=0.25); a.legend(loc="upper left", fontsize=9)
    a.set_ylim(bottom=0); fig.tight_layout()

    # ---- (4) velocity: commanded vs actually flown ------------------------
    if V is not None:
        V_flown = fe.achieved_velocity(t, P)

        def vel_axis(a, k):
            for i in range(N):
                line, = a.plot(t, V[:, i, k], label=LABELS[i])
                a.plot(t, V_flown[:, i, k], "--", color=line.get_color(), alpha=0.9)
        _stack_plot(t, f"{name} - velocity: commanded (solid) vs flown (dashed)",
                    AX_VEL, vel_axis)


def plot_compare(t1, P1, t2, P2, n1, n2):
    """Overlay two logs of the SAME mission, aligned by time (the two worlds
    run at different rates, so aligning by sample index would be wrong).
    """
    grid = np.arange(0.0, min(t1[-1], t2[-1]), 0.1)
    P1, P2 = fe.resample(t1, P1, grid), fe.resample(t2, P2, grid)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"{n1} (solid) vs {n2} (dashed) - same mission",
                 fontsize=13, fontweight="bold")

    for i in range(N):
        ax[0].plot(P1[:, i, 0], P1[:, i, 1], "-", label=f"{n1} d{i+1}")
        ax[0].plot(P2[:, i, 0], P2[:, i, 1], "--", label=f"{n2} d{i+1}")
    ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
    ax[0].set_title("XY trajectory")
    ax[0].axis("equal"); ax[0].legend(fontsize=7, ncol=2); ax[0].grid(True, alpha=0.3)

    twin = fe.twin_error(P1, P2)
    ax[1].plot(grid, twin, color="crimson", linewidth=2)
    ax[1].set_xlabel("t [s]"); ax[1].set_ylabel("mean error [m]")
    ax[1].set_title(f"twin error (steady state {fe.steady_state(twin):.3f} m)")
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()


def main():
    args = sys.argv[1:]
    if not args:                       # no argument: pick a log from this folder
        here = Path(__file__).parent
        args = [str(here / c) for c in ("log_real.csv", "log_mujoco.csv")
                if (here / c).exists()][:1]
    if not args:
        print("No CSV found. Run a mission first, or pass the path:"
              " python plot_logs.py log_mujoco.csv")
        return

    if len(args) == 1:
        t, P, R, V = fe.load(args[0])
        if R is None or V is None:
            print("(old CSV without reference and/or velocity columns -> "
                  "those figures are skipped)")
        plot_one(t, P, R, V, Path(args[0]).stem)
    else:
        t1, P1, *_ = fe.load(args[0])
        t2, P2, *_ = fe.load(args[1])
        plot_compare(t1, P1, t2, P2, Path(args[0]).stem, Path(args[1]).stem)

    plt.show()




if __name__ == "__main__":
    main()
