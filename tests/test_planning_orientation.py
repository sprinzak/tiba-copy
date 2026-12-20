"""Orientation integration checks without ROS or robot motion.

Run: python -m unittest discover -s tests -p test_planning_orientation.py
"""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from spatialmath import SE3

from tiba import drawing_pad, geom, planning, tilt


class FakeInterface:
    def __init__(self, valid=True):
        self.pad = drawing_pad.DrawingPad()
        self.pad.points = np.array([[0, 0, 0], [.2, 0, 0], [.2, .2, 0], [0, .2, 0]])
        self.tool_info = SimpleNamespace(min_radius_mm=1, max_radius_mm=3,
                                         range_mm=4, offset_mm=0)
        self.robot = SimpleNamespace(
            q=np.zeros(7), qr=np.zeros(7), pen_tcp_pose=lambda q: SE3.Rx(np.pi).A,
            qd_lim=np.full(7, 2.), qdd_lim=np.full(7, 10.),
            check_joint_trajectory=lambda q, dq: valid)
        self.motions = []
        self.calls = []
        self.dips = []
        self.safe_mode = False
        self.trajectory_status = True

    def update_handeye(self):
        pass

    def clear_motions(self):
        self.motions = []

    def compute_task_trajectories(self, paths, **kwargs):
        self.calls.append((paths, kwargs))
        return [np.zeros(7)] * 3, [np.zeros(7)] * 3

    def get_last_planned_cfg(self):
        return np.zeros(7)

    def plan_script(self, command, **kwargs):
        self.dips.append(command)

    def plot_trajectory_stats(self):
        pass


def approach(a, b):
    return np.column_stack([np.linspace(a, b, 100), np.tile([1, 0, 0, 0], (100, 1))])


class PlanningOrientationTests(unittest.TestCase):
    def planner(self, columns=5, valid=True):
        interface = FakeInterface(valid)
        planner = planning.TrajectoryPlanner(interface, planner="Pass")
        paths = []
        for y, azimuth in [(30, 0), (70, np.pi/2)]:
            p = np.column_stack([np.linspace(10, 90, 100), np.full(100, y),
                                 np.full(100, 2.), np.full(100, .15),
                                 np.full(100, azimuth)])
            paths.append(p[:, :columns])
        planner.draft = paths
        planner.fit_draft(geom.make_rect(0, 0, .2, .2),
                          src_rect=geom.make_rect(0, 0, 100, 100))
        return planner, interface

    def execute_plan(self, planner, **kwargs):
        with patch.object(planning.tu, "approach", side_effect=approach), \
             patch.object(planning.tu, "lifting_motion", side_effect=
                          lambda a, b, *args, **kw: np.linspace(a, b, 100)):
            planner.compute_and_plan_with_dips(return_to_initial=False, **kwargs)

    def test_orientation_reaches_ik_and_travel_is_upright(self):
        planner, interface = self.planner()
        self.execute_plan(planner)
        self.assertEqual(len(interface.calls), 1)
        poses, options = interface.calls[0]
        self.assertTrue(options["free_roll"])
        self.assertEqual(options["orientation_stiffness"], 1.0)
        self.assertEqual(planner.penup_flags, [True, False, True, False, True])
        self.assertTrue(planner.trajectories_computed)
        for xyz, o, pose in zip(planner.trajectories, planner.orientations, poses):
            pose = np.asarray(pose)
            self.assertEqual(pose.shape, (len(xyz), 7))
            np.testing.assert_allclose(pose[:, :3], xyz)
            np.testing.assert_allclose(np.linalg.norm(pose[:, 3:], axis=1), 1)
        self.assertAlmostEqual(planner.orientations[0][0, 0], 0)
        self.assertAlmostEqual(planner.orientations[-1][-1, 0], 0)
        for a, b in zip(planner.orientations, planner.orientations[1:]):
            self.assertLess(tilt.rotation_between(a[-1:], b[:1])[0], 1e-6)
        o = np.concatenate(planner.orientations)
        self.assertLessEqual(tilt.peak_rate_deg_s(o, planning.cfg.dt),
                             np.rad2deg(planning.cfg.angular_velocity) + 1e-5)

    def test_interstroke_rotation_finishes_at_lift_apex(self):
        old = tilt.orientation(np.full(20, 10), 20)
        new = tilt.orientation(np.full(20, 40), 80)
        stroke1 = np.column_stack([np.linspace(0, .02, 20), np.zeros((20, 2))])
        stroke2 = stroke1 + [.1, .02, 0]
        lift = np.array([[.02, 0, 0], [.04, .01, .02], [.07, .02, .04],
                         [.09, .02, .02], [.1, .02, 0]])
        paths = [stroke1.copy(), lift, stroke2.copy()]
        result = planning.complete_orientations(paths, [old, None, new])
        np.testing.assert_array_equal(result[0], old)
        np.testing.assert_array_equal(result[2], new)
        # Every orientation change is at a fixed, fully raised position.
        changing = np.flatnonzero(np.any(np.abs(np.diff(result[1], axis=0)) > 1e-12, axis=1))
        self.assertGreater(len(changing), 0)
        for i in changing:
            np.testing.assert_allclose(paths[1][i:i+2], np.tile(lift[2], (2, 1)))
        descending = paths[1][:, 2] < lift[2, 2] - 1e-8
        descending[:np.argmax(paths[1][:, 2])] = False
        np.testing.assert_allclose(result[1][descending],
                                   np.tile(new[0], (descending.sum(), 1)))
        self.assertLessEqual(tilt.peak_rate_deg_s(result[1], planning.cfg.dt),
                             np.rad2deg(planning.cfg.angular_velocity) + 1e-5)

    def test_touching_oriented_strokes_still_get_penup(self):
        a = np.array([[0., 0, 0], [.01, 0, 0]])
        b = np.array([[.01, 0, 0], [.02, 0, 0]])
        with patch.object(planning.tu, "lifting_motion", return_value=
                          np.array([[.01, 0, 0], [.01, 0, .02], [.01, 0, 0]])):
            paths, flags = planning.insert_penups([a, b], .02, .3, force=True)
        self.assertEqual(flags, [False, True, False])
        self.assertEqual(len(paths), 3)

    def test_old_paths_keep_fixed_orientation_and_ik_options(self):
        planner, interface = self.planner(3)
        self.execute_plan(planner)
        self.assertIsNone(planner.orientations)
        paths, options = interface.calls[0]
        self.assertNotIn("free_roll", options)
        self.assertNotIn("orientation_stiffness", options)
        expected = interface.pad.get_pen_orientation(interface.robot, None)
        for path in paths:
            np.testing.assert_allclose(np.asarray(path)[:, 3:],
                                       np.tile(expected, (len(path), 1)))

    def test_orientation_stays_aligned_across_dip_chunks(self):
        planner, interface = self.planner()
        self.execute_plan(planner, distance=.01, predip=True)
        self.assertEqual(len(interface.calls), 2)
        self.assertEqual(len(interface.dips), 2)
        self.assertEqual(len(planner.orientations), len(planner.trajectories))

    def test_invalid_joint_motion_is_not_appended_or_overwritten(self):
        planner, interface = self.planner(valid=False)
        self.execute_plan(planner, distance=.01)
        self.assertFalse(interface.trajectory_status)
        self.assertFalse(planner.trajectories_computed)
        self.assertEqual(len(interface.calls), 1)
        self.assertEqual(interface.motions, [])

    def test_resampled_strokes_keep_orientation_and_planner_only_sees_xyz(self):
        source = [np.array([[0, 0, 1, 0, 0], [2, 0, 1, .4, .5]])]
        def resample(samples, **kwargs):
            self.assertEqual(samples[0].shape[1], 3)
            return [np.column_stack([np.linspace(0, 2, 21), np.zeros((21, 2))])], samples
        paths = planning.plan_polylines(resample, source, .1, .3, .02)
        o = planning.planned_orientations(source, paths)[0]
        self.assertEqual(o.shape, (21, 2))
        np.testing.assert_allclose(o[[0, -1]], tilt.clean(source[0][:, 3:]))

    def test_four_columns_get_drawing_relative_azimuth(self):
        planner, interface = self.planner(4)
        self.execute_plan(planner)
        drawing_orientations = [o for o, up in zip(planner.orientations, planner.penup_flags)
                                if not up]
        np.testing.assert_allclose(drawing_orientations[0][:, 1], -np.pi/2)

    def test_public_cartesian_planning_keeps_sidecar(self):
        planner, _ = self.planner()
        paths = planner.plan_cartesian()
        self.assertEqual(len(paths), len(planner.orientations))
        for path, o in zip(paths, planner.orientations):
            self.assertEqual(path.shape[1], 3)
            self.assertEqual(o.shape, (len(path), 2))

    def test_compute_trajectories_keeps_sidecar_after_penups(self):
        planner, _ = self.planner()
        with patch.object(planning.tu, "lifting_motion", side_effect=
                          lambda a, b, *args, **kw: np.linspace(a, b, 100)):
            planner.compute_trajectories(debug=False)
        self.assertEqual(len(planner.trajectories), len(planner.orientations))
        self.assertEqual(planner.penup_flags, [False, True, False])

    def test_json_degrees_are_converted_once(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "drawing.json"
            for columns in (3, 4, 5):
                points = [[0, 0, 1, 20, 90][:columns], [10, 0, 2, 30, 180][:columns]]
                path.write_text(json.dumps({"paths": [points]}))
                loaded = planning.load_thick_paths(path)[0]
                np.testing.assert_array_equal(loaded[:, :3], np.asarray(points)[:, :3])
                np.testing.assert_allclose(loaded[:, 3:], np.deg2rad(np.asarray(points)[:, 3:]))

    def test_bspline_without_calligraph_keeps_orientation_sidecar(self):
        planner, _ = self.planner()
        planner.params.planner = "Calligraph"
        with patch.dict("sys.modules", {"calligraph": None}):
            paths = planner.plan_cartesian()
        self.assertEqual(len(paths), len(planner.orientations))
        for path, o in zip(paths, planner.orientations):
            self.assertEqual(o.shape, (len(path), 2))
            self.assertTrue(np.all(np.isfinite(o)))

    def test_sender_width_split_preserves_angles(self):
        # Importing the sender would connect ROS and launch the GUI.
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / "scripts/tiba_sender.py").read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("split_width", "transform_paths")]
        namespace = dict(np=np, geom=geom, tilt=tilt)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "<sender helpers>", "exec"), namespace)
        p = np.array([[0, 0, 1, .2, .3], [1, 0, 1, .3, .4],
                      [2, 0, 0, .4, .5], [3, 0, 1, .5, .6], [4, 0, 1, .6, .7]])
        parts = namespace["split_width"](p, .25)
        np.testing.assert_array_equal(parts[0], p[:2])
        np.testing.assert_array_equal(parts[1], p[3:])
        matrix = geom.rot_2d(np.pi/2)
        transformed = namespace["transform_paths"](matrix, [p])[0]
        np.testing.assert_allclose(transformed[:, 4], p[:, 4] + np.pi/2)


if __name__ == "__main__":
    unittest.main()
