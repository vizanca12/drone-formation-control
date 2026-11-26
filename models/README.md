# Consensus control for close formation flight — code

Leader–follower consensus control for a small drone formation, implemented for
both a **first-order** (single integrator) and a **second-order** (double
integrator) vehicle model, and evaluated in MuJoCo.

Every module carries NumPy-style docstrings; `python -m pydoc <module>` prints
them.

## Entry points

| file | what it does |
|---|---|
| `swarm_leader_follower_realworld.py` | The control law, the graph, the formation offsets `H`, the obstacle-avoidance layer, the missions and the MuJoCo interface. Run it directly: `python swarm_leader_follower_realworld.py sim square2` |
| `swarm_double_integrator.py` | Standalone second-order version, MuJoCo only. |
| `compare_integrators.py` | Flies both orders on the same mission with matched gains and writes the comparison into `results_integrators/`. |
| `make_report_figures.py` | Regenerates every figure used in the report, off-screen. |
| `formation_error.py` | The error metrics. Single source of truth: every figure and every number in the report uses these definitions. |

## Supporting files

| file | what it does |
|---|---|
| `model/mujoco_scene.py` | Builds the scene: floor, cage, obstacles, markers, drone models. No control logic. |
| `plot_logs.py`, `plot_velocity_per_drone.py`, `plot_command_chain.py` | Plotting from the CSV logs. |
| `friend_formation_adapter.py`, `run_real_mission.py` | The real-flight path: the same control law driving the drones through motion capture. |

## The two metrics

A formation controller has two jobs, and they fail independently, so they are
measured separately throughout:

- **shape error** — the geometry, measured from the *actual* centre of the
  group, so a formation displaced as a whole scores zero;
- **tracking error** — the horizontal distance between the actual centre and
  the commanded one.

Both are defined in `formation_error.py`.

## What the simulation deliberately does not model

The commanded velocity is written straight into MuJoCo's `qvel`, with gravity
off and the attitude locked, which makes each drone *exactly* the single
integrator the consensus theory assumes. The obstacles are drawn but carry no
collision geometry, so nothing in the simulator can push a drone clear of one.

Both choices are intentional: what is measured then belongs to the control law
rather than to an unmodelled motor or to the physics engine. The cost is that
nothing here predicts attitude-dependent behaviour — a real quadrotor moves
sideways by tilting. Details are in `report/`.
