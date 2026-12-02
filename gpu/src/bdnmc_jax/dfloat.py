"""Double-float arithmetic for the float32 runs: a value is an unevaluated pair (hi, lo) of float32 arrays with |lo|
at most half an ulp of hi, ~48 bits in all. Used where float32 cancels catastrophically and the cancellation cannot
be removed algebraically (electron.dsigma_dEe near the window top).

The error-free transformations use only adds, subtracts and products of numbers whose products are exact:
- two_sum (Knuth): s = fl(a + b) and the exact error, with no condition on |a|, |b|;
- two_prod (Dekker) splits each factor by masking the low 12 bits of its significand (not Veltkamp's multiply by
  2^12 + 1, which fused multiply-adds can break), so every partial product has at most 24 bits and is exact. A
  compiler that contracts these products into fused multiply-adds changes no result.
None of it is valid under reassociating ("fast-math") compilation, which XLA does not do by default.
"""
import jax
import jax.numpy as jnp

_MASK = jnp.uint32(0xFFFFF000)


def two_sum(a, b):
    s = a + b
    bp = s - a
    ap = s - bp
    return s, (a - ap) + (b - bp)


def fast_two_sum(a, b):
    """two_sum for |a| >= |b| (or a == 0)."""
    s = a + b
    return s, b - (s - a)


def split(a):
    """a = hi + lo exactly, each with at most 12 significant bits."""
    hi = jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(a, jnp.uint32) & _MASK, a.dtype)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def const(x):
    """A Python float as a double-float pair of float32 constants (hi = fl32(x), lo = fl32(x - hi))."""
    import numpy as np
    hi = np.float32(x)
    return jnp.float32(hi), jnp.float32(x - float(hi))


def add(x, y):
    """(xh, xl) + (yh, yl), accurate also when the two cancel."""
    s, e = two_sum(x[0], y[0])
    t, f = two_sum(x[1], y[1])
    s, e = fast_two_sum(s, e + t)
    return fast_two_sum(s, e + f)


def mul(x, y):
    p, e = two_prod(x[0], y[0])
    return fast_two_sum(p, e + (x[0] * y[1] + x[1] * y[0]))


def value(x):
    return x[0] + x[1]
