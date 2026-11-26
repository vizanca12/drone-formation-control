"""
================================================================================
Produces the four items requested for the report:

    1. screenshots of the simulation WITHOUT obstacles      (png)
    2. tracking error of that run, single vs double         (pdf)
    3. screenshots of the simulation WITH obstacles         (png)
    4. tracking error of that run, single vs double         (pdf)

Everything is rendered off-screen, so no window opens and the script can be
run unattended.

RUN (needs MuJoCo -> use the .venv interpreter):
    python make_report_figures.py

Output goes to report_figures/.
================================================================================
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # off-screen: no window
import matplotlib.pyplot as plt
import mujoco

import swarm_leader_follower_realworld as S
import formation_error as fe
from compare_integrators import DoubleIntegratorFormation

OUT = Path(__file__).with_name("report_figures")
OUT.mkdir(exist_ok=True)

N_DRONES = 3                                # a formation needs three drones
DURATION = 60.0                             # one full lap of the square (4 corners x 12 s) + takeoff
SHOT_TIMES = [4.0, 12.0, 20.0, 28.0, 36.0]  # when to take the screenshots
# Obstacles sit just OUTSIDE the square the formation flies, grazing the
# outermost drone without blocking the reference path. Placed on the path they
# would stop the group from tracking at all, which is not what we want to
# show: the point is that H (the formation) and H2 (the avoidance) coexist,
# the shape being kept while the group still follows the trajectory.
OBSTACLES = [(0.8, 0.40), (-0.8, 0.40)]


def snapshot(sim, path):
    """Save one off-screen image of the current state of the simulation.

    Parameters
    ----------
    sim : swarm_leader_follower_realworld.MujocoInterface
        The running simulation, whose ``model`` and ``data`` are rendered.
    path : str or pathlib.Path
        Where to write the PNG.

    Notes
    -----
    The camera is fixed (distance, azimuth, elevation) so that every figure
    in the report is taken from the same viewpoint and can be compared.
    """
    renderer = mujoco.Renderer(sim.model, height=720, width=960)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [S.REF_CENTER[0], S.REF_CENTER[1], S.ALT]
    camera.distance, camera.azimuth, camera.elevation = 3.9, 90, -52
    mujoco.mj_forward(sim.model, sim.data)
    renderer.update_scene(sim.data, camera)
    plt.imsave(path, renderer.render())


def fly(controller, tag, shots):
    """Fly one mission off-screen and record its tracking error.

    Parameters
    ----------
    controller : object
        Anything exposing ``reference``, ``compute_control`` and
        ``takeoff_time`` -- either order works.
    tag : str
        Prefix for the screenshot file names.
    shots : bool
        Save a screenshot at each time in ``SHOT_TIMES``. Passed False for
        the second controller, since both fly the same path and the images
        would be duplicates.

    Returns
    -------
    times : ndarray, shape (T,)
        Time stamps [s].
    errors : ndarray, shape (T,)
        Horizontal distance between the actual and the commanded centre [m].
    """
    sim = S.MujocoInterface(start_positions=S.ground_start(N_DRONES),
                            use_viewer=False,
                            ref0=controller.reference(0.0)[0])
    times, errors, pending = [], [], list(SHOT_TIMES)
    t = 0.0

    while t < DURATION:
        q = sim.read_positions()
        u = controller.compute_control(t, q)
        sim.send_velocities(u)

        x_ref, _ = controller.reference(max(0.0, t - controller.takeoff_time))
        sim.show_reference(x_ref)
        sim.show_center(q.mean(axis=0))

        times.append(t)
        errors.append(np.linalg.norm(q.mean(axis=0)[:2] - x_ref[:2]))

        if shots and pending and t >= pending[0]:
            snapshot(sim, OUT / f"{tag}_t{int(pending.pop(0)):02d}s.png")

        sim.tick(S.DT)
        t += S.DT

    sim.land()
    return np.array(times), np.array(errors)


def error_plot(runs, title, path):
    """Plot the tracking error over time, one curve per controller.

    Parameters
    ----------
    runs : dict
        Maps ``(name, colour)`` to the ``(times, errors)`` pair returned by
        `fly`.
    title : str
        Figure title.
    path : str or pathlib.Path
        Where to write the PDF.

    Notes
    -----
    Each legend entry carries the steady-state value, computed over the
    second half of the run so that the take-off and the first approach are
    excluded.
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (name, colour), (t, e) in runs.items():
        half = len(e) // 2
        ax.plot(t, e, color=colour, lw=2,
                label=f"{name} (steady state {e[half:].mean():.3f} m)")
    ax.axvline(S.TAKEOFF_TIME, color="gray", ls=":", lw=1, label="end of takeoff")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tracking error [m]")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def scenario(obstacles, tag, title):
    """Fly both orders through one scenario and save its figures.

    Parameters
    ----------
    obstacles : list of (float, float)
        Obstacle centres [m]. An empty list gives the obstacle-free scenario.
    tag : str
        Prefix for every file this scenario writes.
    title : str
        Title of the tracking-error figure.

    Notes
    -----
    Assigns ``S.OBSTACLES`` as a side effect: both the scene builder and the
    avoidance layer read that module-level list.
    """
    S.OBSTACLES = obstacles                 # the world and the law read this
    runs = {}
    for name, colour, build in [("single", "tab:blue", S.LeaderFollowerSingleIntegrator),
                                ("double", "tab:orange", DoubleIntegratorFormation)]:
        controller = build(n_drones=N_DRONES, ref_mode=S.REF_MODE,
                           ref_center=S.REF_CENTER)
        # screenshots only from the single integrator: both fly the same path
        runs[(name, colour)] = fly(controller, tag, shots=(name == "single"))
    error_plot(runs, title, OUT / f"{tag}_tracking_error.pdf")
    print(f"  {tag}: {len(SHOT_TIMES)} png + {tag}_tracking_error.pdf")


def main():
    """Produce every figure the report uses, into ``report_figures/``.

    Runs the two scenarios back to back -- without obstacles, then with two
    of them -- and for each one saves the screenshots and the tracking-error
    plot comparing the two orders.
    """
    print(f"{N_DRONES} drones | trajectory = {S.REF_MODE} | "
          f"gamma = {S.GAMMA} | {DURATION:.0f} s")
    scenario([], "no_obstacles",
             "Tracking error without obstacles")
    scenario(OBSTACLES, "obstacles",
             f"Tracking error with {len(OBSTACLES)} obstacles")
    print(f"\nall files in: {OUT}")


if __name__ == "__main__":
    main()
