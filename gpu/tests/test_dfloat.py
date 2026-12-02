"""dfloat: the error-free transformations are exact for float32 inputs (two_sum, two_prod: the float64 sum and
product of two float32 numbers are exact, 24 + 24 bits), eagerly and compiled (XLA must not reassociate or break the
masked split by contracting into fused multiply-adds), and add / mul keep ~48 bits through cancellation."""
import jax
import jax.numpy as jnp
import numpy as np

from bdnmc_jax import dfloat


def _f32(rs, n, lo=-30, hi=30):
    return (rs.choice([-1, 1], n) * 2.0 ** rs.uniform(lo, hi, n)).astype(np.float32)


def _pair(x):
    return np.asarray(x[0], float) + np.asarray(x[1], float)


def test_error_free_transforms():
    rs = np.random.default_rng(1)
    a, b = _f32(rs, 200_000), _f32(rs, 200_000)
    # near-cancelling sums too
    b[:50_000] = (-a[:50_000] * (1 + rs.uniform(-1e-6, 1e-6, 50_000))).astype(np.float32)
    exact_sum, exact_prod = a.astype(float) + b.astype(float), a.astype(float) * b.astype(float)
    for f in (lambda x, y: (dfloat.two_sum(x, y), dfloat.two_prod(x, y)),
              jax.jit(lambda x, y: (dfloat.two_sum(x, y), dfloat.two_prod(x, y)))):
        s, p = f(jnp.asarray(a), jnp.asarray(b))
        assert s[0].dtype == jnp.float32
        np.testing.assert_array_equal(_pair(s), exact_sum)
        np.testing.assert_array_equal(_pair(p), exact_prod)
        # the masked split: hi + lo == a exactly, each part with at most 12 significant bits
        hi, lo = dfloat.split(jnp.asarray(a))
        np.testing.assert_array_equal(np.asarray(hi, float) + np.asarray(lo, float), a.astype(float))
        for part in (np.asarray(hi), np.asarray(lo)):
            m = np.frexp(part.astype(float))[0] * 2.0 ** 12
            assert np.all(m == np.round(m))


def test_add_mul_cancellation():
    # x y - z with x y ~ z to 1e-5: float32 loses everything, the double-float keeps ~1e-12 of the result
    rs = np.random.default_rng(2)
    x, y = rs.uniform(1, 2, 10_000), rs.uniform(1, 2, 10_000)
    x32, y32 = x.astype(np.float32), y.astype(np.float32)
    z32 = (x32.astype(float) * y32.astype(float) * (1 + rs.uniform(-1e-5, 1e-5, 10_000))).astype(np.float32)
    exact = x32.astype(float) * y32.astype(float) - z32.astype(float)
    zero = jnp.zeros(10_000, jnp.float32)

    @jax.jit
    def f(x, y, z):
        return dfloat.value(dfloat.add(dfloat.mul((x, zero), (y, zero)), (-z, zero)))
    got = np.asarray(f(jnp.asarray(x32), jnp.asarray(y32), jnp.asarray(z32)), float)
    np.testing.assert_allclose(got, exact, rtol=2e-7)  # the result rounded once to float32
    c = dfloat.const(0.00051099895)
    assert abs(float(c[0]) + float(c[1]) - 0.00051099895) < 1e-17
