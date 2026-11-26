"""
================================================================================
ERROR DEFINITIONS -- the single place where every error metric is defined.
================================================================================
compare_integrators.py, make_report_figures.py, plot_logs.py and
plot_velocity_per_drone.py all import from here, so every figure and every
number in the report uses the SAME definitions.

NOTATION
    T = number of samples,  N = number of drones
    P[t,i,:]  measured position of drone i           (T,N,3) [m]
    R[t,i,:]  commanded reference slot of drone i    (T,N,3) [m]
    H[i,:]    offset of drone i from the formation centre (from the CONFIG)

--------------------------------------------------------------------------------
THE THREE ERRORS (they measure different, independent things)
--------------------------------------------------------------------------------

1) SHAPE ERROR -- "is the triangle the right shape?"

       c(t)     = mean_i P[t,i]                        actual centre
       shape(t) = sqrt( 1/N * SUM_i || (P[t,i] - c(t)) - H[i] ||^2 )

   Each drone is taken RELATIVE TO THE ACTUAL CENTRE, which removes where the
   formation is and leaves only its geometry. 0 = perfect triangle, wherever
   the group happens to be. Full 3D. It is an RMS over the drones.

2) TRACKING ERROR -- "is the group where it was told to be?"

       c_cmd(t) = mean_i R[t,i]                        commanded centre
       track(t) = || c(t)_xy - c_cmd(t)_xy ||

   Distance between the actual and the commanded centre, HORIZONTAL PLANE
   ONLY: altitude is handled by the takeoff phase and is not part of the
   trajectory being tracked. Because H is balanced (mean(H) = 0), the mean of
   the reference slots recovers exactly the commanded centre.

   Why keep 1 and 2 apart: a formation controller has two jobs, holding the
   SHAPE and following the TRAJECTORY. A leaderless swarm does the first and
   fails the second; measuring drones against their absolute commanded slots
   would blend both into one number and hide that.

3) TWIN ERROR -- "does the real flight match the simulation?"

       twin(t) = 1/N * SUM_i || P_sim[t,i] - P_real[t,i] ||

   Mean distance between the two worlds, per drone. Requires both logs to be
   resampled onto a COMMON TIME GRID first (see resample): the simulator runs
   at ~20 Hz and the real flight at ~5 Hz, so aligning by sample index would
   compare different instants.

--------------------------------------------------------------------------------
STEADY STATE
--------------------------------------------------------------------------------
Reported numbers use the SECOND HALF of the run (steady_state), which drops
the takeoff and the initial approach so the figure reflects the controller in
regime rather than where the drones happened to start.
================================================================================
"""
import numpy as np

from swarm_leader_follower_realworld import (
    N, FORMATION, LeaderFollowerSingleIntegrator,
)

# Formation offsets, taken from the CONFIG so that the error is always
# measured against the triangle the controller is actually flying.
H = LeaderFollowerSingleIntegrator(n_drones=N, formation_scale=FORMATION).H


# ---------------------------------------------------------------- loading
def load(path, n=N):
    """Read a flight log and split it into time, positions, slots and commands.

    Parameters
    ----------
    path : str or pathlib.Path
        CSV log written by ``run_mission``. Must carry a ``t`` column and the
        per-drone position columns ``x1, y1, z1 ... xN, yN, zN``. The
        reference columns (``rx1`` ...) and the commanded-velocity columns
        (``vx1`` ...) are optional.
    n : int, optional
        Number of drones to read. Defaults to the configured ``N``.

    Returns
    -------
    t : ndarray, shape (T,)
        Time stamps [s].
    P : ndarray, shape (T, n, 3)
        Measured position of each drone [m].
    R : ndarray, shape (T, n, 3) or None
        Reference slot of each drone, ``x_ref(t) + H_i`` [m]. ``None`` when
        the log predates those columns.
    V : ndarray, shape (T, n, 3) or None
        Commanded velocity of each drone [m/s]. ``None`` when absent.

    Notes
    -----
    Only the leader is ever given the reference. ``R`` for a follower is the
    slot it *should* reach, computed by the logger for evaluation -- it is
    never an input to that drone's controller.
    """
    d = np.genfromtxt(path, delimiter=",", names=True)
    names = d.dtype.names or ()

    def grab(prefix):
        return np.stack([np.column_stack([np.atleast_1d(d[f"{prefix}x{i+1}"]),
                                          np.atleast_1d(d[f"{prefix}y{i+1}"]),
                                          np.atleast_1d(d[f"{prefix}z{i+1}"])])
                         for i in range(n)], axis=1)

    return (np.atleast_1d(d["t"]), grab(""),
            grab("r") if "rx1" in names else None,
            grab("v") if "vx1" in names else None)


# ----------------------------------------------------------------- errors
def center(P):
    """Formation centre: the mean of the drone positions.

    Parameters
    ----------
    P : ndarray, shape (T, N, 3)
        Positions over time [m].

    Returns
    -------
    ndarray, shape (T, 3)
        Centre of the formation at each sample [m].
    """
    return P.mean(axis=1)


def offsets_from_log(R):
    """Recover the formation offsets that were actually flown.

    The log stores ``R[t, i] = x_ref(t) + H_i``, so subtracting the mean over
    the drones cancels ``x_ref`` and leaves ``H_i``. Taking the offsets from
    the log rather than from the configuration keeps the error correct even
    when a log was recorded with a different ``FORMATION`` than the one set
    today.

    Parameters
    ----------
    R : ndarray, shape (T, N, 3)
        Reference slot of each drone [m].

    Returns
    -------
    ndarray, shape (N, 3)
        The offsets ``H_i``, constant in time [m].
    """
    return (R - center(R)[:, None, :]).mean(axis=0)          # (N,3)


def shape_error(P, R=None):
    """Shape error: how far the geometry is from the commanded formation.

    Each drone is taken relative to the *actual* centre, which removes where
    the formation is and leaves only its geometry. A group displaced as a
    whole therefore scores zero. Full 3D, root mean square over the drones::

        sqrt( 1/N * SUM_i || (P_i - c) - H_i ||^2 )

    Parameters
    ----------
    P : ndarray, shape (T, N, 3)
        Measured positions [m].
    R : ndarray, shape (T, N, 3), optional
        Reference slots. When given, the offsets are recovered from the log
        itself (see `offsets_from_log`); otherwise the module-level ``H`` is
        used.

    Returns
    -------
    ndarray, shape (T,)
        Shape error at each sample [m]. Zero means the exact commanded
        triangle, wherever the group happens to be.

    See Also
    --------
    tracking_error : The other half of the error, and independent of this one.
    """
    H_used = H if R is None else offsets_from_log(R)
    rel = P - center(P)[:, None, :]                  # position vs the centre
    return np.sqrt(np.mean(np.sum((rel - H_used[None]) ** 2, axis=2), axis=1))


def tracking_error(P, R):
    """Tracking error: distance between the actual and the commanded centre.

    Horizontal plane only -- altitude is handled by the take-off phase and is
    not part of the trajectory being tracked. Because the offsets are balanced
    (``mean(H) = 0``), the mean of the reference slots recovers exactly the
    commanded centre.

    Parameters
    ----------
    P : ndarray, shape (T, N, 3)
        Measured positions [m].
    R : ndarray, shape (T, N, 3)
        Reference slots [m].

    Returns
    -------
    ndarray, shape (T,)
        Tracking error at each sample [m].

    See Also
    --------
    shape_error : The other half of the error, and independent of this one.
    """
    return np.linalg.norm(center(P)[:, :2] - center(R)[:, :2], axis=1)


def twin_error(P_sim, P_real):
    """Mean per-drone distance between the simulated and the real flight.

    Parameters
    ----------
    P_sim, P_real : ndarray, shape (T, N, 3)
        Positions from the two worlds, already on a common time grid [m].

    Returns
    -------
    ndarray, shape (T,)
        Mean distance over the drones at each sample [m].

    See Also
    --------
    resample : Put the two logs on a common grid first. The simulator runs at
        about 20 Hz and the real flight at about 5 Hz, so aligning by sample
        index would compare different instants.
    """
    return np.linalg.norm(P_sim - P_real, axis=2).mean(axis=1)


def steady_state(x, frac=0.5):
    """Mean of the last fraction of a signal: the value in regime.

    Every number reported in the study uses this, so that the take-off and
    the first approach are excluded and the figure reflects the controller
    doing its job rather than where the drones happened to start.

    Parameters
    ----------
    x : array_like, shape (T,)
        A signal over time.
    frac : float, optional
        Fraction of the run to average, taken from the end. Default 0.5.

    Returns
    -------
    float
        Mean of the last ``frac`` of ``x``, in the units of ``x``.
    """
    return float(np.asarray(x)[int(len(x) * (1 - frac)):].mean())


# -------------------------------------------------------------- utilities
def resample(t, A, grid):
    """Interpolate a per-drone signal onto a common time grid.

    Use before comparing two logs recorded at different rates.

    Parameters
    ----------
    t : ndarray, shape (T,)
        Time stamps of ``A`` [s].
    A : ndarray, shape (T, N, 3)
        Signal to interpolate.
    grid : ndarray, shape (T2,)
        Target time stamps [s].

    Returns
    -------
    ndarray, shape (T2, N, 3)
        ``A`` interpolated component by component onto ``grid``.
    """
    out = np.zeros((len(grid), A.shape[1], 3))
    for i in range(A.shape[1]):
        for a in range(3):
            out[:, i, a] = np.interp(grid, t, A[:, i, a])
    return out


def achieved_velocity(t, P, smooth=5):
    """Velocity actually flown, as the derivative of the measured positions.

    Compare against the commanded velocity to see whether the vehicle
    executes what it is told.

    Parameters
    ----------
    t : ndarray, shape (T,)
        Time stamps [s]. Real logs use the wall clock, where two samples can
        share a stamp; a uniform grid is rebuilt when that happens, since the
        derivative would otherwise blow up.
    P : ndarray, shape (T, N, 3)
        Measured positions [m].
    smooth : int, optional
        Width of the moving-average window applied to the result, because
        motion capture is noisy. Default 5; pass 1 to disable.

    Returns
    -------
    ndarray, shape (T, N, 3)
        Flown velocity [m/s].
    """
    t = np.asarray(t, dtype=float)
    # Real logs use the wall clock: two samples can share a timestamp, which
    # would make the derivative blow up. Rebuild a uniform grid if so.
    dt = np.diff(t)
    if len(dt) == 0 or np.any(dt <= 0):
        good = dt[dt > 0]
        step = float(np.median(good)) if good.size else 1.0
        t = t[0] + step * np.arange(len(t))
    V = np.gradient(P, t, axis=0)
    if smooth > 1 and len(t) > smooth:
        k = np.ones(smooth) / smooth
        for i in range(V.shape[1]):
            for a in range(3):
                V[:, i, a] = np.convolve(V[:, i, a], k, mode="same")
    return V


def upper_envelope(t, y):
    """Line through the local maxima of an oscillating signal.

    A decaying or growing oscillation then reads as one clean curve.

    Parameters
    ----------
    t : ndarray, shape (T,)
        Time stamps.
    y : array_like, shape (T,)
        Oscillating signal.

    Returns
    -------
    t_env : ndarray
        The subset of ``t`` at the local maxima, first and last samples
        always included.
    y_env : ndarray
        The matching values of ``y``.
    """
    y = np.asarray(y)
    if len(y) < 3:
        return t, y
    idx = [0] + [i for i in range(1, len(y) - 1)
                 if y[i] >= y[i - 1] and y[i] > y[i + 1]] + [len(y) - 1]
    idx = np.array(idx)
    return t[idx], y[idx]
