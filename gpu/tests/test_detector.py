import math

import jax.numpy as jnp
import numpy as np
import pytest

import bdnmc_jax  # noqa: F401  (enables float64)
from bdnmc_jax import detector


def rays(n, seed=1, spread=0.02):
    rng = np.random.default_rng(seed)
    p = np.column_stack([rng.normal(0, spread, n), rng.normal(0, spread, n), np.ones(n)]) * rng.uniform(0.1, 5, (n, 1))
    return jnp.zeros((n, 3)), jnp.asarray(p)


def test_sphere_central_chord():
    det = detector.Sphere((0.0, 0.0, 100.0), 5.0)
    L, t0, t1 = detector.ldet_sphere(det, jnp.zeros((1, 3)), jnp.asarray([[0.0, 0.0, 2.0]]))
    assert float(L[0]) == pytest.approx(10.0, rel=1e-14)
    assert float(t0[0]) * 2.0 == pytest.approx(95.0, rel=1e-14)


def test_sphere_matches_independent_chord():
    det = detector.Sphere((0.0, -1.9, 491.0), 5.0)
    o, p = rays(20000, spread=0.03)
    L = np.asarray(detector.ldet_sphere(det, o, p)[0])
    u = np.asarray(p) / np.linalg.norm(np.asarray(p), axis=1, keepdims=True)
    c = np.asarray(det.center)
    b = u @ c
    d2 = c @ c - b ** 2
    ref = np.where(d2 < 25.0, 2 * np.sqrt(np.clip(25.0 - d2, 0, None)), 0.0)
    assert (L > 0).sum() > 100
    np.testing.assert_allclose(L, ref, rtol=1e-9, atol=1e-9)


def slab(center, half, o, p):
    """Textbook slab test for an axis-aligned box, independent of the stock algorithm."""
    lo, hi = np.asarray(center) - half, np.asarray(center) + half
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / p, (hi - o) / p
    tmin = np.nanmax(np.minimum(t1, t2), axis=1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=1)
    tmin = np.maximum(tmin, 0)
    return np.where(tmax > tmin, (tmax - tmin) * np.linalg.norm(p, axis=1), 0.0)


def test_unrotated_cuboid_matches_slab():
    det = detector.make_cuboid(0.0, -2.0, 500.0, 3.0, 3.0, 10.0, 0.0, 0.0, 0.0)
    o, p = rays(20000, spread=0.01)
    L = np.asarray(detector.ldet_cuboid(det, o, p)[0])
    ref = slab((0.0, -2.0, 500.0), np.array([1.5, 1.5, 5.0]), np.asarray(o), np.asarray(p))
    assert (L > 0).sum() > 100
    np.testing.assert_allclose(L, ref, rtol=1e-9, atol=1e-9)


def test_rotation_by_quarter_turn_swaps_axes():
    # det-theta = pi/2 rotates z into x: a 10 m long box along z becomes 10 m along x.
    det = detector.make_cuboid(0.0, 0.0, 100.0, 3.0, 3.0, 10.0, 0.0, math.pi / 2, 0.0)
    L = detector.ldet_cuboid(det, jnp.zeros((1, 3)), jnp.asarray([[0.0, 0.0, 1.0]]))[0]
    assert float(L[0]) == pytest.approx(3.0, rel=1e-9)


def tube(center, axis, radius, o, p):
    """Independent finite-cylinder chord: the ray's t interval inside the slab |axial| <= h intersected with the
    interval inside the infinite tube, clipped at t = 0. The ray starts at `o` (not stock's centre-relative o)."""
    c, a = np.asarray(center), np.asarray(axis)
    h = np.linalg.norm(a)
    u = a / h
    d = o - c
    pa, da = p @ u, d @ u
    with np.errstate(divide="ignore", invalid="ignore"):
        s1, s2 = (-h - da) / pa, (h - da) / pa
    slab_lo = np.where(pa == 0, np.where(np.abs(da) <= h, -np.inf, np.inf), np.minimum(s1, s2))
    slab_hi = np.where(pa == 0, np.where(np.abs(da) <= h, np.inf, -np.inf), np.maximum(s1, s2))
    pp = p - pa[:, None] * u
    dp = d - da[:, None] * u
    A, B, C = (pp * pp).sum(1), 2 * (pp * dp).sum(1), (dp * dp).sum(1) - radius ** 2
    disc = B * B - 4 * A * C
    sq = np.sqrt(np.clip(disc, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        r_lo = np.where(A == 0, np.where(C <= 0, -np.inf, np.inf), (-B - sq) / (2 * A))
        r_hi = np.where(A == 0, np.where(C <= 0, np.inf, -np.inf), (-B + sq) / (2 * A))
    r_lo = np.where((A > 0) & (disc < 0), np.inf, r_lo)
    lo = np.maximum(np.maximum(slab_lo, r_lo), 0.0)
    hi = np.minimum(slab_hi, r_hi)
    return np.where(hi > lo, (hi - lo) * np.linalg.norm(p, axis=1), 0.0)


CYLINDERS = [
    (0.0, -2.0, 500.0, 10.0, 3.0, 0.0, 0.0),  # along the beam: front face in, back face or side out
    (0.5, -2.0, 500.0, 8.0, 2.5, 0.3, 0.5),  # tilted
    (0.0, -1.0, 500.0, 6.0, 2.0, math.pi / 2, 0.0),  # across the beam: in and out through the side
]


@pytest.mark.parametrize("args", CYLINDERS)
def test_cylinder_matches_independent_chord(args):
    det = detector.make_cylinder(*args)
    o, p = rays(20000, spread=0.01)
    L, t0, t1 = (np.asarray(a) for a in detector.ldet_cylinder(det, o, p))
    ref = tube(det.center, det.axis, det.radius, np.asarray(o), np.asarray(p))
    assert (L > 0).sum() > 1000 and (L == 0).sum() > 100
    # 10 nm: stock's side quadratic forms X = |b|^2 l.l - (b.l)^2, which cancels for rays near the axis (b_perp ~
    # 0.01 |b|), so short side-clipped chords carry ~1e-9 m of its own rounding (the V0 test holds port = stock at
    # 1e-9 m, same expression)
    np.testing.assert_allclose(L, ref, rtol=1e-9, atol=1e-8)
    hit = L > 0
    np.testing.assert_allclose((t1 - t0)[hit] * np.linalg.norm(np.asarray(p)[hit], axis=1), L[hit], rtol=1e-12)


def test_cylinder_from_inside_has_entry_zero():
    # stock's one-crossing branch: crossing[0] keeps 0, the exit is the crossing
    det = detector.make_cylinder(0.0, 0.0, 0.0, 10.0, 3.0, 0.0, 0.0)
    L, t0, t1 = detector.ldet_cylinder(det, jnp.zeros((2, 3)), jnp.asarray([[0.0, 0.0, 2.0], [1.0, 0.0, 0.0]]))
    np.testing.assert_allclose(np.asarray(L), [5.0, 3.0], rtol=1e-14)
    assert (np.asarray(t0) == 0).all()
    np.testing.assert_allclose(np.asarray(t1), [2.5, 3.0], rtol=1e-14)


def test_cylinder_ray_along_axis_and_parallel_to_faces():
    det = detector.make_cylinder(0.0, 0.0, 100.0, 10.0, 3.0, 0.0, 0.0)
    p = jnp.asarray([[0.0, 0.0, 1.0], [0.0, 0.001, 1.0], [0.0, 0.0, -1.0]])
    L = np.asarray(detector.ldet_cylinder(det, jnp.zeros((3, 3)), p)[0])
    np.testing.assert_allclose(L[:2], 10.0, rtol=1e-6)
    assert L[2] == 0
    # across the axis with b.l = 0 (no face test): the side quadratic alone
    side = detector.make_cylinder(0.0, 0.0, 100.0, 10.0, 3.0, math.pi / 2, 0.0)
    L = np.asarray(detector.ldet_cylinder(side, jnp.zeros((1, 3)), jnp.asarray([[0.0, 0.0, 1.0]]))[0])
    np.testing.assert_allclose(L, 6.0, rtol=1e-12)


@pytest.mark.parametrize("args", CYLINDERS)
def test_cylinder_float32_within_a_millimetre(args):
    # the float32 branch avoids the stock quadratic's cancellation: hits agree with float64 except within rounding
    # of the boundary, and lengths to ~1 mm over a ~500 m baseline
    det = detector.make_cylinder(*args)
    o, p = rays(20000, spread=0.01)
    L64 = np.asarray(detector.ldet_cylinder(det, o, p)[0])
    L32 = np.asarray(detector.ldet_cylinder(det, o.astype(jnp.float32), p.astype(jnp.float32))[0])
    assert L32.dtype == np.float32
    differ = (L32 > 0) != (L64 > 0)
    assert differ.sum() <= 5
    both = (L32 > 0) & (L64 > 0)
    np.testing.assert_allclose(L32[both], L64[both], atol=1e-3)


def test_cylinder_card(tmp_path):
    from bdnmc_jax import card
    path = tmp_path / "c.dat"
    path.write_text("detector cylinder\nx-position 0.5\ny-position -2\nz-position 500\nlength 8\nradius 2.5\n"
                    "det-theta 0.3\ndet-phi 0.5\n")
    det = detector.from_card(card.parse_card(path))
    assert det == detector.make_cylinder(0.5, -2.0, 500.0, 8.0, 2.5, 0.3, 0.5)


@pytest.mark.parametrize("args", CYLINDERS)
def test_cylinder_float32_on_the_rim(args):
    # rays aimed at the rim circles, within float32 rounding of them: stock's crossing count is inconsistent there in
    # float32 (a rim point counted by both its face and side tests, or by neither); the interval form never is, and
    # never returns more than the longest chord
    det = detector.make_cylinder(*args)
    c, a = np.asarray(det.center), np.asarray(det.axis)
    e1 = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 * np.linalg.norm(a) else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a / np.linalg.norm(a), e1)
    rng = np.random.default_rng(3)
    phi = rng.uniform(0, 2 * np.pi, 20000)
    side = np.where(rng.uniform(size=20000) < 0.5, 1.0, -1.0)
    target = c + side[:, None] * a + det.radius * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
    target += rng.normal(0, 3e-5, target.shape)
    p = target * rng.uniform(0.1, 5, (20000, 1)) / np.linalg.norm(target, axis=1, keepdims=True)
    L32, t0, t1 = (np.asarray(x) for x in detector.ldet_cylinder(det, jnp.zeros((20000, 3), jnp.float32),
                                                                   jnp.asarray(p, jnp.float32)))
    assert np.isfinite(L32).all() and (L32 >= 0).all()
    assert L32.max() <= math.hypot(2 * np.linalg.norm(a), 2 * det.radius) * (1 + 1e-5)
    # Within float32's rounding of the input: a ray turned by 2e-7 rad (a few float32 eps; ~1e-4 m at 500 m) changes
    # a grazing chord by up to centimetres (sqrt(R^2 - w^2) near tangency), so the float32 chord must lie within the
    # spread of the float64 chords of the turned rays, plus 1 mm.
    refs = [tube(det.center, det.axis, det.radius, np.zeros((20000, 3)), p)]
    for k in range(3):
        for s in (-1.0, 1.0):
            d = np.zeros(3)
            d[k] = s * 2e-7
            refs.append(tube(det.center, det.axis, det.radius, np.zeros((20000, 3)),
                             p + d * np.linalg.norm(p, axis=1, keepdims=True)))
    refs = np.array(refs)
    assert (L32 >= refs.min(0) - 1e-3).all() and (L32 <= refs.max(0) + 1e-3).all()
    np.testing.assert_allclose(np.median(np.abs(L32 - refs[0])), 0, atol=1e-4)
