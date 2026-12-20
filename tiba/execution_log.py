"""Record what the robot actually did and compare it with the plan.

Robot side: TibaInterface._exec_joint_motion saves raw planned and measured
joints (save_execution). Analysis side: `python -m tiba.execution_log <npz>`
runs forward kinematics with your tool and pad settings and prints the
planned-vs-measured pen azimuth and tilt.

Pen axis (tip -> top of the pen) = minus the z axis of the pen TCP frame
(the planner points tcp z into the pad, see DrawingPad.get_pen_orientation).
Tilt = angle to the pad normal; azimuth = atan2(y, x) of the axis in pad axes,
the same convention as tiba/tilt.py.
"""
import os
import sys
import time
import numpy as np

MIN_TILT_DEG = 3.0   # below this the azimuth is meaningless


def pen_axes_in_pad(tcp_rotations, pad_rotation):
    """tcp_rotations: Nx3x3 (world), pad_rotation: 3x3 (pad axes in world).
    Returns Nx3 unit pen axes in pad axes."""
    z_tcp = np.asarray(tcp_rotations)[:, :3, 2]
    return (-z_tcp) @ np.asarray(pad_rotation)       # row-wise R_pad^T v


def tilt_azimuth(axes):
    """Nx3 pen axes -> Nx2 [tilt, azimuth] in degrees (azimuth in -180..180)."""
    axes = np.asarray(axes, dtype=float)
    tilt = np.arccos(np.clip(axes[:, 2], -1, 1))
    az = np.arctan2(axes[:, 1], axes[:, 0])
    return np.rad2deg(np.column_stack([tilt, az]))


def orientations_from_joints(robot, Q, pad_frame):
    Q = np.asarray(Q, dtype=float)
    rots = np.array([robot.pen_tcp_frame(q)[:3, :3] for q in Q])
    return tilt_azimuth(pen_axes_in_pad(rots, np.asarray(pad_frame)[:3, :3]))


def wrap_deg(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def summarize(planned, measured, min_tilt_deg=MIN_TILT_DEG):
    """planned, measured: Nx2 [tilt, az] degrees on the same time base.
    Returns a dict of error statistics over samples that are really tilted."""
    n = min(len(planned), len(measured))
    p, m = np.asarray(planned)[:n], np.asarray(measured)[:n]
    ok = (p[:, 0] > min_tilt_deg) & (m[:, 0] > min_tilt_deg)
    out = {"samples": int(n), "tilted_samples": int(ok.sum())}
    if not ok.any():
        return out
    d_az = wrap_deg(m[ok, 1] - p[ok, 1])
    d_tilt = m[ok, 0] - p[ok, 0]
    out.update(az_err_mean=float(d_az.mean()), az_err_std=float(d_az.std()),
               az_err_max_abs=float(np.abs(d_az).max()),
               tilt_err_mean=float(d_tilt.mean()), tilt_err_max_abs=float(np.abs(d_tilt).max()))
    return out


def save_execution(Q, dQ, measured_q, dt, status, folder="logs/executions"):
    """Robot-side: save the raw planned and measured joints only (no robot
    model needed, so it is safe to run on the machine that drives the arm).
    measured_q holds one joint reading per 1 kHz control tick, aligned with
    Q[:len(measured_q)] (reading i is taken just before command i is sent).
    Copy the file to the machine with your tool/pad settings and run
    `python -m tiba.execution_log <npz> --settings <dir> --tool <name>`."""
    path = os.path.join(folder, time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(path, exist_ok=True)
    file = os.path.join(path, "execution.npz")
    np.savez(file, Q=np.asarray(Q, dtype=float), dQ=np.asarray(dQ, dtype=float),
             measured_q=np.asarray(measured_q, dtype=float).reshape(-1, 7),
             dt=dt, status=status)
    print("Saved execution:", os.path.abspath(file), flush=True)
    return file


def analyze(file, robot, pad_frame, min_tilt_deg=MIN_TILT_DEG):
    """Forward kinematics of planned and measured joints -> pen tilt/azimuth
    in the pad frame. Returns (planned, measured) Nx2 degrees."""
    d = np.load(file)
    Q, mq = d["Q"], d["measured_q"]
    n = min(len(Q), len(mq))
    return (orientations_from_joints(robot, Q[:n], pad_frame),
            orientations_from_joints(robot, mq[:n], pad_frame))


def report(planned, measured, min_tilt_deg=MIN_TILT_DEG):
    p, m = np.asarray(planned), np.asarray(measured)
    print("samples:", len(m))
    print("overall:", summarize(p, m, min_tilt_deg))
    ok = (p[:, 0] > min_tilt_deg) & (m[:, 0] > min_tilt_deg)
    groups = np.round(p[ok, 1] / 15.0) * 15.0
    for g in np.unique(groups):
        sel = np.flatnonzero(ok)[groups == g]
        if len(sel) < 20:
            continue
        stats = summarize(p[sel], m[sel], min_tilt_deg)
        print("planned az %6.1f: %s" % (g, {k: round(v, 2) for k, v in stats.items()
                                            if k.startswith(("az", "tilt"))}))
        print("   planned tilt %.1f  measured tilt %.1f  measured az %.1f" % (
            p[sel, 0].mean(), m[sel, 0].mean(), m[sel, 1].mean()))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--settings", default="robots/dafi/settings",
                    help="folder with tools.json and drawing_pad.json")
    ap.add_argument("--tool", default="marker")
    args = ap.parse_args()
    from tiba import robot as robot_mod, drawing_pad, utils
    tools = utils.load_json(os.path.join(args.settings, "tools.json"))
    pad = drawing_pad.DrawingPad(os.path.join(args.settings, "drawing_pad.json"))
    pad.load()
    pad.update()
    bot = robot_mod.TibaRobot(**tools[args.tool], pad_pose=pad.get_pose_rec())
    planned, measured = analyze(args.npz, bot, pad.frame)
    report(planned, measured)
