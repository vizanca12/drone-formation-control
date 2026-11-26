"""
The whole command chain in one figure, per axis:

    u  (the control law)  ->  rc  (what was really sent)  ->  flown (measured)

Reads the controller-cycle log, which carries all three:
    wx, wy, wz               the velocity the law asked for  [m/s, world]
    cmd_lr, cmd_fb, cmd_ud   the rc command actually transmitted
    vx, vy, vz               the velocity the drone reached  [m/s, world]
    delta_yaw                the angle used in the world->body conversion

To make the three comparable, rc is converted BACK to m/s in the world frame:
the rc range is undone with V_MAX, and the world->body transform is inverted.
If the conversion in the controller is correct, the rc curve lies on top of u.
Wherever it does not, the fault is in the conversion, not in the vehicle.

Run:
    python plot_command_chain.py                                # default log
    python plot_command_chain.py RUN_1_controller_cycle_outputs.csv
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

AXES = ["vx [m/s]", "vy [m/s]", "vz [m/s]"]


def scale_from_log(v, cmd, min_v=0.02):
    """Recover rc-per-(m/s) from the log itself, so the plot does not depend
    on knowing V_MAX: it is measured from the data.
    """
    m = np.abs(v) > min_v
    return float(np.polyfit(v[m], cmd[m], 1)[0]) if m.sum() > 3 else np.nan


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "RUN_1_controller_cycle_outputs.csv"
    d = np.genfromtxt(path, delimiter=",", names=True)
    t = d["t"] - d["t"][0]

    u = np.column_stack([d["wx"], d["wy"], d["wz"]])          # the law
    flown = np.column_stack([d["vx"], d["vy"], d["vz"]])      # measured
    rc = np.column_stack([d["cmd_lr"], d["cmd_fb"], d["cmd_ud"]])

    # rc -> m/s in the BODY frame, using the scale measured from this log
    k_lr = scale_from_log(d["wy"], d["cmd_lr"])
    k_fb = scale_from_log(d["wx"], d["cmd_fb"])
    k_ud = scale_from_log(d["wz"], d["cmd_ud"])
    lr, fb = rc[:, 0] / abs(k_lr), rc[:, 1] / abs(k_fb)
    ud = rc[:, 2] / abs(k_ud)

    # BODY -> WORLD. The controller uses
    #     lr = vx sin(p) + vy cos(p)
    #     fb = vx cos(p) - vy sin(p)
    # whose matrix has determinant -1, so it is its own inverse.
    p = np.radians(d["delta_yaw"])
    sent = np.column_stack([lr * np.sin(p) + fb * np.cos(p),
                            lr * np.cos(p) - fb * np.sin(p),
                            ud])

    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    fig.suptitle(f"command chain - {Path(path).stem}\n"
                 "u (law)  vs  rc actually sent  vs  velocity flown",
                 fontsize=13, fontweight="bold")

    for k, a in enumerate(ax):
        a.plot(t, u[:, k], color="tab:blue", lw=2.2, label="u (control law)")
        a.plot(t, sent[:, k], color="tab:green", lw=1.6, label="rc sent (back to m/s)")
        a.plot(t, flown[:, k], color="tab:red", lw=1.2, ls="--", alpha=0.85,
               label="flown (measured)")
        a.axhline(0, color="gray", lw=0.6, alpha=0.5)
        a.set_ylabel(AXES[k])
        a.grid(True, alpha=0.25)
        agree = np.corrcoef(u[:, k], sent[:, k])[0, 1]
        a.set_title(f"correlation u vs rc = {agree:+.2f}"
                    f"   (+1 = conversion faithful, -1 = axis inverted)",
                    fontsize=9)
    ax[0].legend(loc="upper right", fontsize=9)
    ax[-1].set_xlabel("Time [s]")
    fig.tight_layout()

    print("=" * 60)
    print(f" scale measured from the log (rc per m/s)")
    print(f"   lr = {k_lr:+8.1f}   ->  V_MAX = {abs(100/k_lr):.3f} m/s")
    print(f"   fb = {k_fb:+8.1f}   ->  V_MAX = {abs(100/k_fb):.3f} m/s")
    print(f"   ud = {k_ud:+8.1f}   ->  V_MAX = {abs(100/k_ud):.3f} m/s")
    print(f" delta_yaw: median {np.median(d['delta_yaw']):+.2f} deg "
          f"(range {d['delta_yaw'].min():+.2f} .. {d['delta_yaw'].max():+.2f})")
    print("-" * 60)
    for k, name in enumerate("xyz"):
        print(f"   v{name}: correlation u vs rc = "
              f"{np.corrcoef(u[:, k], sent[:, k])[0, 1]:+.2f}")
    print("=" * 60)

    plt.show()


if __name__ == "__main__":
    main()
