"""Per-point pen orientation (tilt + azimuth) for the planning pipeline.

The planners resample paths and insert pen-up moves, so an orientation
given on the INPUT points has to be re-attached to the PLANNED samples.
Numpy/scipy only, so it can be tested without the robot stack.

Conventions
-----------
* An orientation is an Nx2 array [tilt, azimuth] per point, in RADIANS.
  Files and GUI use degrees; `orientation()` converts once at load time.
* tilt:    angle between the pen and the pad normal (0 = perpendicular).
* azimuth: direction the TOP of the pen leans toward, counter-clockwise
           from +x of the drawing (after fit_to_box: from +x of the pad).
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

# Below this tilt the pen counts as upright and its azimuth is meaningless.
MIN_TILT_DEG = 0.5

# Default limit on how fast the pen may turn (degrees/second), the repo's
# default angular velocity. planning.py passes np.rad2deg(cfg.angular_velocity).
DEFAULT_MAX_RATE_DEG_S = 60.0


def orientation(tilt_deg, azimuth_deg=0.0):
    """Degrees -> Nx2 [tilt, azimuth] in radians.
    `azimuth_deg` can be one number for all points."""
    tilt = np.deg2rad(np.asarray(tilt_deg, dtype=float)).reshape(-1)
    az = np.broadcast_to(np.deg2rad(np.asarray(azimuth_deg, dtype=float)), tilt.shape)
    return np.column_stack([tilt, az])


def clean(o, min_tilt_deg=MIN_TILT_DEG):
    """Prepare one stroke's orientations for interpolation. Returns a copy.

    1. Upright points (tilt < min_tilt_deg) get the azimuth of the nearest
       tilted point, so the pen never twists while (nearly) upright.
       A stroke that is upright everywhere gets azimuth 0.
    2. Azimuth is unwrapped (350, 10 -> 350, 370) so interpolation goes the
       short way across 0/360 deg.
    """
    o = np.array(o, dtype=float)
    tilted = o[:, 0] >= np.deg2rad(min_tilt_deg)
    if not tilted.any():
        o[:, 1] = 0.0
        return o
    idx = np.flatnonzero(tilted)                 # indices of tilted points
    pos = np.arange(len(o))
    j = np.searchsorted(idx, pos)                # first tilted index >= pos
    left = idx[np.clip(j - 1, 0, len(idx) - 1)]
    right = idx[np.clip(j, 0, len(idx) - 1)]
    nearest = np.where(np.abs(pos - left) <= np.abs(right - pos), left, right)
    o[:, 1] = o[nearest, 1]                      # tilted points keep their own
    o[:, 1] = np.unwrap(o[:, 1])
    return o


def _arclength(P):
    """Cumulative distance along a path, measured in XY."""
    P = np.asarray(P, dtype=float)[:, :2]
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def transfer_tilt(src_xy, src_o, dst_xy):
    """Orientation for every point of `dst_xy`, from the orientation `src_o`
    given on the points of `src_xy` (the same stroke before planning).

    Points are matched by their relative position along the stroke (0 at the
    start, 1 at the end, measured in XY), so the planner may use any number
    of points with any spacing. Tilt and (cleaned) azimuth are interpolated
    with PCHIP: smooth, never overshoots, exact at the source points. A point
    given twice with different values switches at that spot.
    Returns Nx2 [tilt, az] with N = len(dst_xy).
    """
    o = clean(src_o)
    n = len(dst_xy)
    s_src, s_dst = _arclength(src_xy), _arclength(dst_xy)
    if len(o) == 1 or s_src[-1] <= 0 or s_dst[-1] <= 0:
        return np.repeat(o[:1], n, axis=0)        # a dot: use the first value
    # A repeated point means "switch here" (e.g. new azimuth at a corner): keep
    # both by separating them by a negligible amount, so the change happens at
    # that spot instead of being spread over the next segment.
    u_src = s_src / s_src[-1] + 1e-9 * np.arange(len(s_src))
    u_src = (u_src - u_src[0]) / (u_src[-1] - u_src[0])
    u_dst = s_dst / s_dst[-1]
    return PchipInterpolator(u_src, o, axis=0)(u_dst)


def match_paths(src_paths, dst_paths):
    """For every planned path, the index of the input stroke it came from.
    Planners keep the order but may drop degenerate strokes, so each planned
    path is matched on its start and end point, taking the next stroke in
    order when several fit equally well. Both lists must be in the SAME
    coordinates (the fitted draft, not the raw input)."""
    starts = np.array([np.asarray(P, dtype=float)[0, :2] for P in src_paths])
    ends = np.array([np.asarray(P, dtype=float)[-1, :2] for P in src_paths])
    out, nxt = [], 0                              # nxt: first stroke not used yet
    for Q in dst_paths:
        Q = np.asarray(Q, dtype=float)
        cost = np.linalg.norm(starts - Q[0, :2], axis=1) + np.linalg.norm(ends - Q[-1, :2], axis=1)
        best = np.flatnonzero(cost <= cost.min() + 1e-9)
        ahead = best[best >= nxt]
        i = int(ahead[0] if len(ahead) else best[0])
        out.append(i)
        nxt = i + 1
    return out


def tilts_for_paths(src_paths, src_orientations, dst_paths):
    """Orientation for every planned path: a list in the same order as
    `dst_paths`, each Nx2 [tilt, az] with one row per planned point."""
    idx = match_paths(src_paths, dst_paths)
    return [transfer_tilt(src_paths[i], src_orientations[i], Q) for i, Q in zip(idx, dst_paths)]


def align_to_flags(stroke_orientations, penup_flags):
    """Spread the stroke orientations over a sequence of paths in which pen-up
    moves have been inserted: one entry per path, the next stroke orientation
    for every drawing path (flag False) and None for every pen-up (flag True).
    The planner only ever inserts pen-ups between strokes, never reorders."""
    n_strokes = sum(1 for up in penup_flags if not up)
    if n_strokes != len(stroke_orientations):
        raise ValueError("%d drawing paths but %d stroke orientations"
                         % (n_strokes, len(stroke_orientations)))
    it = iter(stroke_orientations)
    return [None if up else next(it) for up in penup_flags]


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def fill_tilts(paths, known, ramp_frac=0.25):
    """One Nx2 [tilt, az] array per path, for a sequence executed one after
    the other (e.g. one dip chunk). `known` has one entry per path: the
    orientation of a stroke, or None for pen-ups, arrival and departure.

    Strokes are returned unchanged. Every other path brings the pen upright:
    over its first `ramp_frac` the tilt eases (smoothstep) from the previous
    stroke's end tilt to 0, keeping the previous azimuth; over its last
    `ramp_frac` it eases from 0 to the next stroke's start tilt, with the
    next azimuth. The azimuth switches where the pen is most upright, so the
    switch costs (almost) no rotation. The arrival starts upright and the
    departure ends upright. `ramp_frac` is clipped to [0, 0.5]; 0 keeps the
    pen upright for the whole move (with a jump at the joins).
    """
    ramp_frac = float(np.clip(ramp_frac, 0.0, 0.5))
    out = []
    for i, P in enumerate(paths):
        if known[i] is not None:
            out.append(np.array(known[i], dtype=float))
            continue
        n = len(P)
        prev = known[i - 1][-1] if i > 0 and known[i - 1] is not None else None
        nxt = known[i + 1][0] if i + 1 < len(paths) and known[i + 1] is not None else None
        a_tilt = prev[0] if prev is not None else 0.0
        b_tilt = nxt[0] if nxt is not None else 0.0
        a_az = prev[1] if prev is not None else (nxt[1] if nxt is not None else 0.0)
        b_az = nxt[1] if nxt is not None else a_az
        u = np.linspace(0.0, 1.0, n)
        if ramp_frac > 0:
            t = (a_tilt * (1.0 - _smoothstep(u / ramp_frac))
                 + b_tilt * _smoothstep((u - (1.0 - ramp_frac)) / ramp_frac))
        else:
            t = np.zeros(n)
        low = np.flatnonzero(t <= t.min() + 1e-12)
        k = low[len(low) // 2]                    # middle of the most upright part
        az = np.where(np.arange(n) < k, a_az, b_az)
        out.append(np.column_stack([t, az]))
    return out


def pen_axes(o):
    """Unit pen directions (tip -> top of the pen), Nx3, from [tilt, az].
    x, y in the same axes as the azimuth; z along the pad normal."""
    o = np.atleast_2d(np.asarray(o, dtype=float))
    t, a = o[:, 0], o[:, 1]
    return np.column_stack([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])


def rotation_between(o1, o2):
    """Angle (radians) the pen axis turns between two orientation arrays,
    point by point."""
    d = np.sum(pen_axes(o1) * pen_axes(o2), axis=1)
    return np.arccos(np.clip(d, -1.0, 1.0))


def _wrap(a):
    """Angle difference wrapped to [-pi, pi): the short way round."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def peak_rate_deg_s(o, dt):
    """Fastest turn of the pen axis in a sequence of orientations (deg/s)."""
    o = np.asarray(o, dtype=float)
    if len(o) < 2:
        return 0.0
    return float(np.rad2deg(rotation_between(o[:-1], o[1:]).max()) / dt)


def _step_bound(a, b):
    """Upper bound on how far the pen turns from orientation a to b:
    sqrt(dtilt^2 + (sin(larger tilt) * daz)^2), azimuth taken the short way.
    It is never smaller than the true angle, so limiting it is safe."""
    dtilt = b[0] - a[0]
    daz = _wrap(b[1] - a[1])
    s = np.sin(min(max(a[0], b[0]), np.pi / 2))
    return np.hypot(dtilt, s * daz), dtilt, daz


def _pull(fixed, moving, step):
    """Move `moving` toward `fixed` just enough that the turn is <= step."""
    m, dtilt, daz = _step_bound(fixed, moving)
    if m <= step:
        return moving
    k = step / m
    return np.array([fixed[0] + k * dtilt, fixed[1] + k * daz])


def _max_change_deg(a, b):
    """Largest turn between two orientation sequences; exactly 0 where unchanged."""
    changed = np.any(a != b, axis=1)
    if not changed.any():
        return 0.0
    return float(np.rad2deg(rotation_between(a[changed], b[changed]).max()))


def limit_rate(orientations, dt, max_rate_deg_s=DEFAULT_MAX_RATE_DEG_S):
    """Limit how fast the pen turns, across a sequence of per-path arrays
    executed one after the other (e.g. one dip chunk). dt = cfg.dt.

    Tilt and azimuth are slowed down together. A forward pass and then a
    backward pass spread a too-fast change over the samples before and after
    it (the backward pass alone guarantees the limit). Orientations that are
    already slow enough are not changed. With max_rate_deg_s=None nothing is
    changed. Returns (list of arrays, report dict).
    """
    arrs = [np.array(o, dtype=float) for o in orientations]
    lengths = [len(o) for o in arrs]
    orig = np.concatenate(arrs, axis=0)
    x = orig.copy()
    before = peak_rate_deg_s(orig, dt)
    if max_rate_deg_s is not None and len(x) > 1:
        step = np.deg2rad(max_rate_deg_s) * dt
        for i in range(1, len(x)):
            x[i] = _pull(x[i - 1], x[i], step)
        for i in range(len(x) - 2, -1, -1):
            x[i] = _pull(x[i + 1], x[i], step)
    report = {
        "peak_before_deg_s": before,
        "peak_after_deg_s": peak_rate_deg_s(x, dt),
        "max_change_deg": _max_change_deg(orig, x),
    }
    return list(np.split(x, np.cumsum(lengths)[:-1])), report


def transform_azimuth(az, mat):
    """Azimuths (radians) measured in the drawing -> the same directions after
    the 2d transform `mat` (3x3 or 2x2), e.g. the drawing -> pad matrix from
    fit_to_box. Each direction (cos az, sin az) goes through the linear part
    of `mat` like the points do (flip, rotation; scale and translation do not
    change a direction). Returns unwrapped azimuths."""
    az = np.asarray(az, dtype=float)
    A = np.asarray(mat, dtype=float)[:2, :2]
    d = np.column_stack([np.cos(az), np.sin(az)]) @ A.T
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def retime_for_rotation(P, o, dt, max_rate_deg_s=DEFAULT_MAX_RATE_DEG_S, ramp_s=0.3):
    """Slow a planned stroke down where its orientation turns faster than
    allowed, instead of letting the orientation lag (limit_rate).

    P: planned samples (N x any columns, e.g. x, y, z), one every dt seconds.
    o: their orientations (N x 2 [tilt, az], radians).
    The path is unchanged: the samples are re-spaced in time along it.

    1. Allowed speed, as a fraction k of the planned speed, at every sample:
       small enough that the pen turns no faster than max_rate_deg_s in the
       intervals on either side (k = 1 where nothing turns too fast).
    2. k is smoothed so the pen slows down and speeds up gradually: it may
       change by at most dt / ramp_s per original sample, and it varies
       linearly between samples, so the speed never jumps.
    3. New samples, still one every dt, are placed along the stretched time
       (computed exactly for the linearly varying speed), interpolating
       positions and orientations between the old samples.

    Returns (P, o, info). If nothing turns too fast, P and o are returned
    unchanged. info["added_s"] is the extra time, info["max_stretch"] how
    many times slower the pen moves at its slowest.
    """
    P = np.asarray(P, dtype=float)
    o = np.array(o, dtype=float)
    n = len(P)
    info = {"added_s": 0.0, "max_stretch": 1.0}
    if n < 2 or max_rate_deg_s is None:
        return P, o, info
    o[:, 1] = np.unwrap(o[:, 1])
    step = 0.95 * np.deg2rad(max_rate_deg_s) * dt       # small safety margin
    turn = rotation_between(o[:-1], o[1:])               # per interval
    if np.all(turn <= step):
        return P, o, info
    k_int = np.minimum(1.0, step / np.maximum(turn, 1e-15))
    k = np.ones(n)                                       # allowed speed at each sample
    k[:-1] = np.minimum(k[:-1], k_int)
    k[1:] = np.minimum(k[1:], k_int)
    d = dt / ramp_s                                      # max change of k per sample
    for i in range(1, n):
        k[i] = min(k[i], k[i - 1] + d)
    for i in range(n - 2, -1, -1):
        k[i] = min(k[i], k[i + 1] + d)
    # time (in units of dt) to cross each interval with k varying linearly
    ka, kb = k[:-1], k[1:]
    dk = kb - ka
    flat = np.abs(dk) < 1e-12
    dur = np.where(flat, 1.0 / ka, np.log(kb / ka) / np.where(flat, 1.0, dk))
    t = np.concatenate([[0.0], np.cumsum(dur)])          # new time of each old sample
    m = int(np.ceil(t[-1])) + 1
    tn = np.linspace(0.0, t[-1], m)
    j = np.clip(np.searchsorted(t, tn, side="right") - 1, 0, n - 2)
    tau = tn - t[j]
    u = np.where(flat[j], ka[j] * tau,
                 ka[j] * (np.exp(dk[j] * tau) - 1) / np.where(flat[j], 1.0, dk[j]))
    f = np.clip(u, 0.0, 1.0)[:, None]
    P2 = P[j] * (1 - f) + P[j + 1] * f
    o2 = o[j] * (1 - f) + o[j + 1] * f
    info = {"added_s": (m - n) * dt, "max_stretch": float(1.0 / k.min())}
    return P2, o2, info