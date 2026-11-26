# Consensus-Based Formation Control for Multi-Drone Systems

Research internship (PRe) at the U2IS laboratory, ENSTA Paris (2026). Supervisor: Mario Gleirscher.

Three quadrotors fly in a close triangular formation with a leader–follower consensus law. Only the leader knows the reference trajectory. The followers keep their place in the formation using their neighbours' positions only. The same control law runs in MuJoCo and, through a small adapter, on real drones tracked by motion capture.

![Simulation with obstacles](experiments/report_figures/obstacles/obstacles_t20s.png)

## Method

- **Formation as consensus.** Each drone's slot in the shape is subtracted from its position (`E_i = x_i - H_i`). Keeping the formation then becomes a consensus problem on `E`, solved with the graph Laplacian (Ren, 2007).
- **Leader–follower.** A directed communication graph pins only the leader to the reference. A leaderless variant is included for comparison: it forms the shape but cannot be steered.
- **First vs second order.** The law is implemented with the drone modelled as a single integrator (velocity command) and as a double integrator (acceleration command, Ren 2008). Both fly the same mission with matched gains.
- **Obstacle avoidance.** A repulsive layer steers the drones around virtual obstacles and keeps them apart from each other. It is added on top of the formation offsets, so the formation and the avoidance coexist.
- **Two error metrics.** Shape error measures the geometry relative to the group's actual centre. Tracking error measures the distance between that centre and the commanded one. Both are defined in `models/formation_error.py`.

## Results

- Doubling the consensus gain halves both errors, so the law itself sets no ceiling. The limit comes from the vehicle: peak speed also doubles with the gain and becomes unflyable before the errors stop improving.
- Neither formulation wins outright. The first-order law tracks the reference more closely. The second-order law holds the formation about twice as tightly.

The full analysis is in the report: [`report/Rapport_PRE2026_Zancheta_Vinicius.pdf`](report/Rapport_PRE2026_Zancheta_Vinicius.pdf).

## Repository layout

| Folder | Content |
|---|---|
| `models/` | Control law, MuJoCo simulation, metrics, plotting scripts and the real-flight adapter. See [`models/README.md`](models/README.md) |
| `experiments/` | Simulation and real-flight logs (CSV), report figures, photos and video of the flight tests |
| `report/` | LaTeX sources and PDF of the report, and the defence slides |
| `assets/bitcraze_crazyflie_2/` | Crazyflie 2 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (MIT licence) |

## Run

```bash
pip install mujoco numpy matplotlib
cd models
python swarm_leader_follower_realworld.py sim square2   # interactive viewer
python compare_integrators.py                           # single vs double integrator
python make_report_figures.py                           # regenerate the report figures, off-screen
```

The real-flight scripts (`run_real_mission.py`, `friend_formation_adapter.py`) plug the same control law into the laboratory's flight stack (controller, drone and motion-capture classes), which is not part of this repository.

## Real-flight tests

Photos, logs and a video of the first flights in the laboratory's arena are in [`experiments/real-flight/`](experiments/real-flight/).

![Real flight](experiments/real-flight/frames/flight_t36s.jpg)
