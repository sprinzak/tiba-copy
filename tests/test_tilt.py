"""Tests for tiba/tilt.py. No robot needed. Run from the repo root:
    python tests/test_tilt.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tiba import tilt

D = np.rad2deg


# --- step 1: orientation, clean -------------------------------------------

def test_orientation_converts_degrees():
    o = tilt.orientation([0, 30, 90], [0, 45, 180])
    assert o.shape == (3, 2)
    assert np.allclose(D(o), [[0, 0], [30, 45], [90, 180]])


def test_orientation_one_azimuth_for_all():
    o = tilt.orientation([10, 20, 30], 45)
    assert np.allclose(D(o[:, 1]), 45)


def test_clean_unwraps_azimuth():
    o = tilt.clean(tilt.orientation([20, 20, 20], [340, 355, 10]))
    assert np.allclose(D(o[:, 1]), [340, 355, 370])      # short way across 360


def test_clean_fills_upright_points_from_nearest_tilted():
    # upright at both ends and in the middle; nearest tilted azimuth wins
    o = tilt.clean(tilt.orientation([0, 20, 20, 0, 0, 30, 0], [99, 10, 10, 99, 99, 50, 99]))
    assert np.allclose(D(o[:, 1]), [10, 10, 10, 10, 50, 50, 50])
    assert np.allclose(D(o[:, 0]), [0, 20, 20, 0, 0, 30, 0])  # tilt untouched


def test_clean_all_upright_gives_azimuth_zero():
    o = tilt.clean(tilt.orientation([0, 0, 0], [45, 90, 180]))
    assert np.allclose(o[:, 1], 0)


def test_clean_does_not_modify_input():
    o = tilt.orientation([0, 20], [99, 10])
    before = o.copy()
    tilt.clean(o)
    assert np.array_equal(o, before)


# --- step 2: transfer_tilt, match_paths, tilts_for_paths ------------------

def line(x0, x1, n, y=0.0):
    return np.column_stack([np.linspace(x0, x1, n), np.full(n, y)])


def test_transfer_exact_at_source_points():
    src = line(0, 3, 4)                                   # points at x = 0, 1, 2, 3
    o = tilt.orientation([0, 10, 25, 30], [0, 20, 40, 60])
    dst = line(0, 3, 31)                                  # x = 0, 0.1, ..., 3
    r = tilt.transfer_tilt(src, o, dst)
    assert r.shape == (31, 2)
    assert np.allclose(D(r[[0, 10, 20, 30]]), [[0, 20], [10, 20], [25, 40], [30, 60]])
    # (first point is upright, so clean() gave it the azimuth of its neighbour)


def test_transfer_no_overshoot_and_monotone():
    src = line(0, 3, 4)
    o = tilt.orientation([0, 10, 25, 30], 0)
    r = D(tilt.transfer_tilt(src, o, line(0, 3, 301))[:, 0])
    assert r.min() >= -1e-9 and r.max() <= 30 + 1e-9
    assert np.all(np.diff(r) >= -1e-9)


def test_transfer_uses_position_along_stroke_not_index():
    # planner bunches its samples at the start: values follow position, not index
    src = line(0, 10, 2)
    o = tilt.orientation([0, 20], 0)
    dst = np.column_stack([[0, 1, 2, 3, 10], np.zeros(5)])
    r = D(tilt.transfer_tilt(src, o, dst)[:, 0])
    assert np.allclose(r, [0, 2, 4, 6, 20])


def test_transfer_across_the_seam_goes_the_short_way():
    src = line(0, 1, 2)
    o = tilt.orientation([20, 20], [350, 10])
    r = D(tilt.transfer_tilt(src, o, line(0, 1, 5))[:, 1]) % 360
    assert np.allclose(r, [350, 355, 0, 5, 10])


def test_transfer_dot_and_single_point():
    o = tilt.orientation([15], [30])
    r = tilt.transfer_tilt([[1, 1]], o, line(0, 1, 4))
    assert np.allclose(D(r), [[15, 30]] * 4)
    o = tilt.orientation([15, 25], [30, 30])
    r = tilt.transfer_tilt([[1, 1], [1, 1]], o, [[1, 1], [1, 1], [1, 1]])  # zero length
    assert np.allclose(D(r), [[15, 30]] * 3)


def test_match_paths_in_order_and_with_a_dropped_stroke():
    src = [line(0, 1, 5, y=0), line(0, 1, 5, y=1), line(0, 1, 5, y=2)]
    assert tilt.match_paths(src, [line(0, 1, 9, y=0), line(0, 1, 9, y=1), line(0, 1, 9, y=2)]) == [0, 1, 2]
    assert tilt.match_paths(src, [line(0, 1, 9, y=0), line(0, 1, 9, y=2)]) == [0, 2]


def test_match_paths_same_place_twice_keeps_order():
    # two identical strokes (drawn twice): first planned -> 0, second -> 1
    src = [line(0, 1, 5), line(0, 1, 5)]
    assert tilt.match_paths(src, [line(0, 1, 7), line(0, 1, 7)]) == [0, 1]


def test_tilts_for_paths_one_array_per_planned_path():
    src = [line(0, 1, 2, y=0), line(0, 1, 2, y=1)]
    oris = [tilt.orientation([0, 10], 0), tilt.orientation([20, 20], 90)]
    dst = [line(0, 1, 11, y=0), line(0, 1, 6, y=1)]
    r = tilt.tilts_for_paths(src, oris, dst)
    assert [len(x) for x in r] == [11, 6]
    assert np.allclose(D(r[0][-1]), [10, 0]) and np.allclose(D(r[1][0]), [20, 90])


# --- step 3: align_to_flags, fill_tilts, pen_axes -------------------------

def test_align_to_flags():
    a, b = tilt.orientation([10], 0), tilt.orientation([20], 0)
    r = tilt.align_to_flags([a, b], [True, False, True, False, True])
    assert r[0] is None and r[1] is a and r[2] is None and r[3] is b and r[4] is None


def test_align_to_flags_count_mismatch_raises():
    try:
        tilt.align_to_flags([tilt.orientation([10], 0)], [False, True, False])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_pen_axes():
    ax = tilt.pen_axes(tilt.orientation([0, 30, 90], [0, 90, 180]))
    assert np.allclose(ax, [[0, 0, 1], [0, 0.5, np.sqrt(3) / 2], [-1, 0, 0]])


def chunk(stroke1, stroke2, n_lift=41):
    """arrival, stroke, lift, stroke, departure -- like the planner builds it"""
    paths = [np.zeros((21, 3)), np.zeros((len(stroke1), 3)), np.zeros((n_lift, 3)),
             np.zeros((len(stroke2), 3)), np.zeros((21, 3))]
    known = tilt.align_to_flags([stroke1, stroke2], [True, False, True, False, True])
    return paths, known


def test_fill_strokes_unchanged():
    s1, s2 = tilt.orientation(np.full(10, 30), 0), tilt.orientation(np.full(10, 20), 90)
    paths, known = chunk(s1, s2)
    f = tilt.fill_tilts(paths, known)
    assert np.array_equal(f[1], s1) and np.array_equal(f[3], s2)
    assert [len(x) for x in f] == [len(p) for p in paths]


def test_fill_lift_joins_strokes_without_jumps():
    s1, s2 = tilt.orientation(np.full(10, 30), 0), tilt.orientation(np.full(10, 20), 90)
    paths, known = chunk(s1, s2)
    arrival, _, lift, _, departure = tilt.fill_tilts(paths, known)
    assert np.isclose(arrival[0, 0], 0) and np.allclose(arrival[-1], s1[0])   # up -> stroke 1
    assert np.allclose(lift[0], s1[-1]) and np.allclose(lift[-1], s2[0])     # stroke 1 -> stroke 2
    assert np.isclose(D(lift[:, 0].min()), 0)                               # upright in between
    assert np.allclose(departure[0], s2[-1]) and np.isclose(departure[-1, 0], 0)


def test_fill_azimuth_switches_only_while_upright():
    s1, s2 = tilt.orientation(np.full(10, 30), 0), tilt.orientation(np.full(10, 30), 180)
    paths, known = chunk(s1, s2)
    lift = tilt.fill_tilts(paths, known)[2]
    k = np.flatnonzero(np.diff(lift[:, 1]))                # where the azimuth changes
    assert len(k) == 1 and D(lift[k[0], 0]) < 1e-6 and D(lift[k[0] + 1, 0]) < 1e-6
    # leaning 30 one way, then 30 the other way: total rotation = 30 + 30
    total = D(tilt.rotation_between(lift[:-1], lift[1:]).sum())
    assert np.isclose(total, 60, atol=0.01)


def test_fill_ramp_zero_keeps_pen_upright():
    s1, s2 = tilt.orientation(np.full(10, 30), 0), tilt.orientation(np.full(10, 20), 90)
    paths, known = chunk(s1, s2)
    f = tilt.fill_tilts(paths, known, ramp_frac=0)
    assert np.allclose(f[0][:, 0], 0) and np.allclose(f[2][:, 0], 0) and np.allclose(f[4][:, 0], 0)


# --- step 4: limit_rate ---------------------------------------------------

DT = 0.01


def test_limit_leaves_slow_changes_alone():
    o = tilt.orientation(np.linspace(0, 20, 100), np.linspace(0, 30, 100))  # ~20 deg/s
    out, rep = tilt.limit_rate([o], DT, 60)
    assert np.array_equal(out[0], o) and rep["max_change_deg"] == 0


def test_limit_tilt_jump_is_spread_and_bounded():
    o = tilt.orientation(np.r_[np.zeros(100), np.full(100, 30)], 0)        # 0 -> 30 at once
    out, rep = tilt.limit_rate([o], DT, 60)
    r = out[0]
    assert rep["peak_before_deg_s"] > 1000 and rep["peak_after_deg_s"] <= 60 + 1e-6
    assert D(r[99, 0]) > 0 and D(r[100, 0]) < 30           # changed on both sides of the jump
    assert np.allclose(r[:50], o[:50]) and np.allclose(r[150:], o[150:])   # far away untouched


def test_limit_azimuth_jump_is_bounded():
    o = tilt.orientation(np.full(200, 20), np.r_[np.zeros(100), np.full(100, 170)])
    out, rep = tilt.limit_rate([o], DT, 60)
    assert rep["peak_after_deg_s"] <= 60 + 1e-6


def test_limit_azimuth_change_while_upright_is_free():
    o = tilt.orientation(np.zeros(4), [0, 90, 180, 270])   # upright: no rotation at all
    out, rep = tilt.limit_rate([o], DT, 60)
    assert rep["peak_before_deg_s"] < 1e-6 and np.array_equal(out[0], o)


def test_limit_does_not_see_a_jump_at_the_seam():
    o = tilt.orientation([20, 20, 20], [358.5, 359.5, 0.5])  # 1 deg steps, written wrapped
    out, rep = tilt.limit_rate([o], DT, 60)
    assert np.array_equal(out[0], o)


def test_limit_works_across_paths_of_a_chunk():
    a = tilt.orientation(np.full(50, 0), 0)
    b = tilt.orientation(np.full(50, 30), 0)                # jump at the join
    out, rep = tilt.limit_rate([a, b], DT, 60)
    assert [len(x) for x in out] == [50, 50]
    assert rep["peak_after_deg_s"] <= 60 + 1e-6
    assert D(out[0][-1, 0]) > 0 and D(out[1][0, 0]) < 30


def test_limit_none_changes_nothing():
    o = tilt.orientation(np.r_[np.zeros(10), np.full(10, 30)], 0)
    out, rep = tilt.limit_rate([o], DT, None)
    assert np.array_equal(out[0], o) and rep["peak_before_deg_s"] > 1000


# --- step 5: transform_azimuth --------------------------------------------

def rot(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


FLIP_Y = np.diag([1.0, -1.0, 1.0])
FIT_TO_BOX = rot(-90) @ FLIP_Y     # what fit_to_box does before scaling: (x, y) -> (-y, -x)


def test_transform_identity_and_rotation():
    az = np.radians([0, 45, 90, 180])
    assert np.allclose(tilt.transform_azimuth(az, np.eye(3)), az)
    assert np.allclose(D(tilt.transform_azimuth(az, rot(90))) % 360, [90, 135, 180, 270])


def test_transform_mirror_flips_the_sign():
    r = D(tilt.transform_azimuth(np.radians([30, 90]), FLIP_Y))
    assert np.allclose(r, [-30, -90])


def test_transform_like_fit_to_box():
    # drawing +x lands on pad -y (-90 deg), drawing +y on pad -x (180 deg)
    r = D(tilt.transform_azimuth(np.radians([0, 90]), FIT_TO_BOX)) % 360
    assert np.allclose(r, [270, 180])
    # same as pushing a point along the direction through the matrix
    p = (FIT_TO_BOX @ [np.cos(np.radians(30)), np.sin(np.radians(30)), 0])[:2]
    expected = np.degrees(np.arctan2(p[1], p[0])) % 360
    assert np.isclose(D(tilt.transform_azimuth(np.radians([30]), FIT_TO_BOX))[0] % 360, expected)


def test_transform_ignores_scale_and_translation():
    m = FIT_TO_BOX @ np.diag([0.004, 0.004, 1.0])
    m[:2, 2] = [0.3, -0.1]
    az = np.radians([10, 100, 200])
    assert np.allclose(tilt.transform_azimuth(az, m), tilt.transform_azimuth(az, FIT_TO_BOX))


def test_transform_output_is_unwrapped():
    az = np.radians(np.linspace(0, 720, 145))         # two full turns, 5 deg steps
    r = D(tilt.transform_azimuth(az, FIT_TO_BOX))
    assert np.allclose(np.abs(np.diff(r)), 5)


def test_retime_slows_rotation_preserving_endpoints():
    p = np.column_stack([np.linspace(0, .1, 100), np.zeros((100, 2))])
    o = tilt.orientation(np.full(100, 30.), np.linspace(0, 180, 100))
    q, orientations, info = tilt.retime_for_rotation(p, o, .01, 60.)
    assert len(q) > len(p)
    assert info['added_s'] > 0
    np.testing.assert_allclose(q[[0, -1]], p[[0, -1]], atol=1e-12)
    np.testing.assert_allclose(orientations[[0, -1]], o[[0, -1]], atol=1e-12)
    assert np.max(tilt.rotation_between(orientations[:-1], orientations[1:])) <= np.deg2rad(60.)*.01


def test_repeated_point_switches_orientation_at_that_location():
    xy = np.array([[0., 0.], [1., 0.], [1., 0.], [2., 0.]])
    o = tilt.orientation(np.full(4, 30.), [0., 0., 90., 90.])
    target = np.array([[0., 0.], [.99, 0.], [1.01, 0.], [2., 0.]])
    result = tilt.transfer_tilt(xy, o, target)
    np.testing.assert_allclose(np.rad2deg(result[:, 1]), [0., 0., 90., 90.], atol=1e-5)


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    failed = 0
    for name, f in tests:
        try:
            f()
            print("ok      ", name)
        except Exception as e:
            failed += 1
            print("FAILED  ", name, "->", repr(e))
    print("\n%d passed, %d failed" % (len(tests) - failed, failed))
    sys.exit(1 if failed else 0)