"""Detector path length `Ldet`, vectorised over rays (stock src/detector.cpp).

A ray is (origin, p): position = origin + t * p, with p the DM three-momentum. Each function returns
(L, t_enter, t_exit): the path length in metres (0 for a miss) and the crossing parameters that stock stores in
`Particle::crossing` (used by `Generate_Position`). The `END_SET` branches (a particle that decays on its way,
Inelastic_Dark_Matter's chi_2) are `ldet_decaying`.
"""
from dataclasses import dataclass
import math

import jax.numpy as jnp
import numpy as np

from .card import stod


@dataclass(frozen=True)
class Sphere:
    center: tuple
    radius: float


@dataclass(frozen=True)
class Cylinder:
    center: tuple
    axis: tuple  # stock detector_cylinder::l: from the centre to the centre of one circular face (half the length)
    radius: float


def make_cylinder(x, y, z, length, radius, theta, phi):
    """detector_cylinder constructor; the card passes (length, radius, det-theta, det-phi)."""
    axis = (length * math.cos(phi) * math.sin(theta) / 2, length * math.sin(phi) * math.sin(theta) / 2,
            length * math.cos(theta) / 2)
    return Cylinder((x, y, z), axis, radius)


@dataclass(frozen=True)
class Cuboid:
    center: tuple
    faces: tuple  # 6 x 3: vectors from the centre to the face centres (stock detector_cuboid::face)
    face_dist: tuple  # width, height, length


def xyx_rotate(t1, t2, t3, v):
    """detector.cpp XYX_rotate, in place on a 3-vector (proper Euler XYX)."""
    x, y, z = v
    return (
        x * math.cos(t2) + z * math.cos(t3) * math.sin(t2) + y * math.sin(t2) * math.sin(t3),
        x * math.sin(t1) * math.sin(t2) + z * (-math.cos(t2) * math.cos(t3) * math.sin(t1) - math.cos(t1) * math.sin(t3))
        + y * (math.cos(t1) * math.cos(t3) - math.cos(t2) * math.sin(t1) * math.sin(t3)),
        -x * math.cos(t1) * math.sin(t2) + y * (math.cos(t3) * math.sin(t1) + math.cos(t1) * math.cos(t2) * math.sin(t3))
        + z * (math.cos(t1) * math.cos(t2) * math.cos(t3) - math.sin(t1) * math.sin(t3)),
    )


def make_cuboid(x, y, z, width, height, length, phi, theta, psi):
    """detector_cuboid constructor; the card passes (width, height, length, det-phi, det-theta, det-psi)."""
    axes = [(width / 2.0, 0.0, 0.0), (0.0, height / 2.0, 0.0), (0.0, 0.0, length / 2.0)]
    faces = [xyx_rotate(phi, theta, psi, a) for a in axes]
    faces += [tuple(-c for c in f) for f in faces]
    return Cuboid((x, y, z), tuple(faces), (width, height, length))


def from_card(card):
    """Parameter::Build_Detector: sphere, cylinder and cuboid (stock's three shapes)."""
    k = card.keymap
    shape = k.get("detector")
    pos = tuple(stod(k[a]) for a in ("x-position", "y-position", "z-position"))
    if shape == "sphere":
        return Sphere(pos, stod(k["radius"]))
    if shape == "cylinder":
        return make_cylinder(*pos, *(stod(k[a]) for a in ("length", "radius", "det-theta", "det-phi")))
    if shape == "cuboid":
        return make_cuboid(*pos, *(stod(k[a]) for a in ("width", "height", "length", "det-phi", "det-theta",
                                                         "det-psi")))
    raise NotImplementedError(f"detector shape {shape!r} is not ported yet")


def _dot(a, b):
    # Same summation order as detector.cpp ip(): a0*b0 + a1*b1 + a2*b2.
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def ldet_sphere(det, origin, p):
    """detector_sphere::Ldet."""
    r = jnp.asarray(det.center)
    o = r - origin
    A = _dot(p, p)
    B = -2 * _dot(o, p)
    if A.dtype == jnp.float32:
        # B^2 - 4AC cancels terms of order (2 |o| |p|)^2; in float32 that costs up to ~0.3 m of a 10 m chord. The same
        # discriminant from the perpendicular offset w = o - t0 p of the closest approach: 4 A (R^2 - |w|^2).
        t0 = _dot(o, p) / jnp.where(A == 0, 1.0, A)
        w = o - t0[..., None] * p
        disc = 4 * A * (det.radius ** 2 - _dot(w, w))
    else:
        C = _dot(o, o) - det.radius ** 2
        disc = B ** 2 - 4 * A * C
    miss = (disc < 0) | (A == 0)
    sq = jnp.sqrt(jnp.where(miss, 0.0, disc))
    A_safe = jnp.where(A == 0, 1.0, A)
    t_in = jnp.maximum((-B - sq) / (2 * A_safe), 0.0)
    t_out = jnp.maximum((-B + sq) / (2 * A_safe), 0.0)
    hit = ~miss & (t_out > t_in)
    L = jnp.where(hit, (t_out - t_in) * jnp.sqrt(A), 0.0)
    return L, jnp.where(hit, t_in, 0.0), jnp.where(hit, t_out, 0.0)


def ldet_cylinder(det, origin, p):
    """detector_cylinder::Ldet. Stock collects the crossing parameters t > 0 in order: the +l face (B1) and the -l
    face (B2) when the ray is not parallel to them and meets them within the radius, then, while fewer than two are
    found, the two roots of the side quadratic (B3, B4) whose axial coordinate is strictly inside the faces.

    Two crossings: entry and exit sorted, L = (exit - entry)|p|. One (the ray starts inside): `crossing[0]` keeps
    its initial 0, the exit is the crossing, L = t|p|. None: a miss. More than two only happens on the rim within
    rounding; stock throws there (an uncaught `size_t`, which ends the run), so the port returns L = NaN, which the
    pipeline refuses (`ldet_ok`). float32 uses `_ldet_cylinder_interval` instead.
    """
    if p.dtype == jnp.float32:
        return _ldet_cylinder_interval(det, origin, p)
    r = jnp.asarray(det.center, dtype=p.dtype)
    o = r - origin
    lv = det.axis
    l = jnp.asarray(lv, dtype=p.dtype)
    ll = lv[0] * lv[0] + lv[1] * lv[1] + lv[2] * lv[2]
    R = det.radius
    bl = _dot(p, l)
    ol = _dot(o, l)
    nz = bl != 0
    bl_safe = jnp.where(nz, bl, 1.0)
    B1 = (ol + ll) / bl_safe
    R1 = B1[..., None] * p - l - o
    f1 = nz & (B1 > 0) & (jnp.sqrt(_dot(R1, R1)) <= R)
    B2 = (ol - ll) / bl_safe
    R2 = B2[..., None] * p + l - o
    f2 = nz & (B2 > 0) & (jnp.sqrt(_dot(R2, R2)) <= R)
    side = (f1.astype(jnp.int32) + f2) < 2
    X = -(bl * bl) + _dot(p, p) * ll
    Y = -2 * _dot(o, p) * ll + 2 * bl * ol
    Z = -(ol * ol) - R * R * ll + _dot(o, o) * ll
    sqr_arg = Y * Y - 4 * X * Z
    # X = 0 (ray along the axis): stock divides by zero; its B3, B4 are then NaN or inf and fail the A test.
    has = side & (sqr_arg > 0) & (X != 0)
    sq = jnp.sqrt(jnp.where(has, sqr_arg, 0.0))
    X_safe = jnp.where(X != 0, X, 1.0)
    B3 = (-Y + sq) / (2 * X_safe)
    B4 = (-Y - sq) / (2 * X_safe)
    A3 = (B3 * bl - ol) / ll
    A4 = (B4 * bl - ol) / ll
    s3 = has & (B3 > 0) & (A3 > -1) & (A3 < 1)
    s4 = has & (B4 > 0) & (A4 > -1) & (A4 < 1)
    ts = jnp.stack([B1, B2, B3, B4], axis=-1)
    ok4 = jnp.stack([f1, f2, s3, s4], axis=-1)
    count = jnp.sum(ok4, axis=-1)
    lo = jnp.min(jnp.where(ok4, ts, jnp.inf), axis=-1)
    hi = jnp.max(jnp.where(ok4, ts, -jnp.inf), axis=-1)
    two, one = count == 2, count == 1
    t_in = jnp.where(two, lo, 0.0)
    t_out = jnp.where(two | one, hi, 0.0)
    L = jnp.where(two | one, (t_out - t_in) * jnp.sqrt(_dot(p, p)), 0.0)
    L = jnp.where(count > 2, jnp.nan, L)
    return L, t_in, t_out


def _ldet_cylinder_interval(det, origin, p):
    """The cylinder chord in float32, as the intersection of two t intervals: inside the slab between the faces and
    inside the infinite tube, clipped at t = 0 (entry 0 for a ray that starts inside, as stock).

    Stock's crossing count is not usable in float32: its face test (distance from the face centre <= R) and its side
    test (axial coordinate strictly inside the faces) round differently near the rim, so a rim point is counted
    twice (three crossings: stock aborts) or by neither test (one crossing, read as a ray from inside: a path from
    the origin, hundreds of metres). The intervals cannot disagree with each other. The tube interval comes from the
    components perpendicular to the axis, t0 +- sqrt(R^2 - |w|^2) / |b_perp| with w the perpendicular offset at the
    closest approach t0: stock's quadratic cancels (o.l)^2 against |o|^2 l.l, which float32 cannot afford for a
    detector hundreds of metres away. Agrees with stock's chord within rounding (tests/test_detector.py).
    """
    r = jnp.asarray(det.center, dtype=p.dtype)  # dtype: a float32 test under x64 stays float32
    o = r - origin
    lv = det.axis
    h = math.sqrt(lv[0] * lv[0] + lv[1] * lv[1] + lv[2] * lv[2])
    u = jnp.asarray(tuple(c / h for c in lv), dtype=p.dtype)
    R = det.radius
    pa, oa = _dot(p, u), _dot(o, u)  # the ray's axial coordinate relative to the centre is t pa - oa
    par = pa == 0
    pa_safe = jnp.where(par, 1.0, pa)
    s1, s2 = (oa - h) / pa_safe, (oa + h) / pa_safe
    in_slab = jnp.abs(oa) <= h  # for a ray parallel to the faces
    slab_lo = jnp.where(par, jnp.where(in_slab, -jnp.inf, jnp.inf), jnp.minimum(s1, s2))
    slab_hi = jnp.where(par, jnp.where(in_slab, jnp.inf, -jnp.inf), jnp.maximum(s1, s2))
    bp = p - pa[..., None] * u
    op = o - oa[..., None] * u
    bb = _dot(bp, bp)
    along = bb == 0
    bb_safe = jnp.where(along, 1.0, bb)
    t0 = _dot(op, bp) / bb_safe
    w = op - t0[..., None] * bp
    h2 = R * R - _dot(w, w)
    dt = jnp.sqrt(jnp.maximum(h2, 0.0) / bb_safe)
    in_tube = _dot(op, op) < R * R  # for a ray along the axis
    tube_lo = jnp.where(along, jnp.where(in_tube, -jnp.inf, jnp.inf), jnp.where(h2 > 0, t0 - dt, jnp.inf))
    tube_hi = jnp.where(along, jnp.where(in_tube, jnp.inf, -jnp.inf), jnp.where(h2 > 0, t0 + dt, -jnp.inf))
    lo = jnp.maximum(jnp.maximum(slab_lo, tube_lo), 0.0)
    hi = jnp.minimum(slab_hi, tube_hi)
    hit = hi > lo
    t_in = jnp.where(hit, lo, 0.0)
    t_out = jnp.where(hit, hi, 0.0)
    return jnp.where(hit, (t_out - t_in) * jnp.sqrt(_dot(p, p)), 0.0), t_in, t_out


def ldet_cuboid(det, origin, p):
    """detector_cuboid::Ldet, branch for branch (the three face pairs are processed in stock order)."""
    r = jnp.asarray(det.center)
    o = r - origin
    faces = np.asarray(det.faces)
    shape = origin.shape[:-1]
    entry = jnp.zeros(shape)
    exit_ = jnp.zeros(shape)
    dead = jnp.zeros(shape, dtype=bool)
    for i in range(3):
        f, g = jnp.asarray(faces[i]), jnp.asarray(faces[i + 3])
        ff = faces[i][0] * faces[i][0] + faces[i][1] * faces[i][1] + faces[i][2] * faces[i][2]
        gg = faces[i + 3][0] * faces[i + 3][0] + faces[i + 3][1] * faces[i + 3][1] + faces[i + 3][2] * faces[i + 3][2]
        fd = det.face_dist[i]
        bot1 = _dot(p, f)
        bot2 = _dot(p, g)
        par = bot1 == 0
        # Ray parallel to this face pair: it must lie between the two faces.
        d1 = jnp.abs((ff + _dot(o, f)) / fd * 2)
        d2 = jnp.abs((gg + _dot(o, g)) / fd * 2)
        dead = dead | (par & ((d1 > fd) | (d2 > fd)))

        ft1 = _dot(o, f) + ff
        ft2 = _dot(o, g) + gg
        safe1 = jnp.where(par, 1.0, bot1)
        safe2 = jnp.where(par, 1.0, bot2)
        detc1 = ft1 / safe1
        detc2 = ft2 / safe2
        swap = (ft1 > 0) & (ft2 <= 0)
        enter = (ft1 <= 0) | swap
        detc1, detc2 = jnp.where(swap, detc2, detc1), jnp.where(swap, detc1, detc2)

        live = ~par & ~dead
        dead = dead | (live & enter & (detc1 > detc2))
        live = live & ~dead
        entry = jnp.where(live & enter & (detc1 > entry), detc1, entry)
        upd1 = live & ~enter & (detc1 > 0) & ((detc1 < exit_) | (exit_ == 0))
        exit_ = jnp.where(upd1, detc1, exit_)
        upd2 = live & (detc2 > 0) & ((detc2 < exit_) | (exit_ == 0))
        exit_ = jnp.where(upd2, detc2, exit_)
    hit = ~dead & (entry < exit_) & (entry >= 0)
    L = jnp.where(hit, (exit_ - entry) * jnp.sqrt(_dot(p, p)), 0.0)
    return L, jnp.where(hit, entry, 0.0), jnp.where(hit, exit_, 0.0)


def ldet(det, origin, p):
    if isinstance(det, Sphere):
        return ldet_sphere(det, origin, p)
    if isinstance(det, Cuboid):
        return ldet_cuboid(det, origin, p)
    if isinstance(det, Cylinder):
        return ldet_cylinder(det, origin, p)
    raise TypeError(det)


def ldet_decaying(det, origin, p, dec):
    """Ldet of a particle with END_SET: it decays at path parameter `dec` (Particle::dec_time, position = origin +
    dec * p). Stock's three shapes truncate differently (detector.cpp):
    - cuboid: exit = dec when dec < exit; a miss when entry >= exit;
    - cylinder: a miss when dec < entry, otherwise exit = dec (one crossing, a ray from inside: the exit);
    - sphere: `Ldetexit = DM.END_SET` (true, 1) when dec < exit, so the exit becomes path parameter 1 (a stock bug,
      kept): a particle decaying before its exit misses unless its entry is below 1.
    Returns (L, t_enter, t_exit) as ldet, with the truncated exit."""
    L, a, b = ldet(det, origin, p)
    early = dec < b
    b2 = jnp.where(early, 1.0 if isinstance(det, Sphere) else dec, b)
    ok = (L > 0) & (b2 > a)
    L2 = jnp.where(early, (b2 - a) * jnp.sqrt(_dot(p, p)), L)
    return jnp.where(ok, L2, 0.0), jnp.where(ok, a, 0.0), jnp.where(ok, b2, 0.0)
