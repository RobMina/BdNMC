"""Counter-based random numbers and a batched rejection sampler.

Every draw is keyed by (seed, channel, block, stage, round), with threefry (JAX's default PRNG, identical on CPU and
GPU). A block is a fixed number of trials, so the numbers a trial sees do not depend on how many blocks one call
processes: results are reproducible for a given seed whatever the batch size or device split (goal P3).
"""
from functools import partial

import jax
import jax.numpy as jnp

BLOCK = 1 << 16  # trials per reproducibility unit; changing it changes every random stream
# Device dtypes: float64/int64, or float32/int32 with BDNMC_JAX_PRECISION=float32 (see the package docstring).
FLOAT = jax.dtypes.canonicalize_dtype(jnp.float64)
INT = jax.dtypes.canonicalize_dtype(jnp.int64)

# Stage ids (fold_in constants); new stages get new ids, existing ids never change meaning.
CHANNEL, PARENT, PARENT_PHI, DECAY, ACCEPT, RECOIL, RECOIL_PHI, POSITION, OFFSHELL, TARGET, PION_CHARGE, \
    DELTA_DECAY, SIGNAL_DECAY, IDM_TIMES, IDM_MESON, IDM_CHAIN, IDM_RECOIL_DECAY = range(17)
# TARGET: NCE_nucleon's and Pion_Inelastic's proton/neutron choice; PION_CHARGE: Pion_Inelastic_Charged's pi0 or
# charged pion; DELTA_DECAY: the Delta -> N pi angles; SIGNAL_DECAY: Dark_Scalar's decay channel and angles
# (Inelastic_Dark_Matter's DM2_Signal_Decay too); IDM_*: Inelastic_Dark_Matter's lifetimes and two-body angles, the
# off-shell meson decay, the chi_2 decay chain and the decay of a scattered chi_2 (new streams; the earlier ones
# are unchanged)


def block_key(seed, channel, block):
    key = jax.random.key(seed)
    return jax.random.fold_in(jax.random.fold_in(key, channel), block)


def uniform(key, stage, shape):
    """U[0, 1) (FLOAT) for one stage of one block."""
    return jax.random.uniform(jax.random.fold_in(key, stage), shape, dtype=FLOAT)


@partial(jax.jit, static_argnames=("propose", "n", "pool", "max_rounds"))
def rejection(key, propose, fmax, n, pool, max_rounds=10_000, params=None):
    """Draw n accepted samples, in proposal order, from `propose(key, pool) -> (x (pool, d), f (pool,))`, or
    `propose(key, pool, params)` when `params` (traced, e.g. a mass) is given.

    A proposal is accepted when f > u * fmax (stock's test). Rounds of `pool` proposals repeat, each with its own
    key, until n are accepted. Returns (x (n, d), filled, n_proposed, n_over) where n_over counts proposals with
    f > fmax: the target is then clipped, and the caller must treat a nonzero count as a failure unless clipping
    is what it means to reproduce (stock Sanford-Wang's fixed bar). The caller must also check filled == n
    (fewer means max_rounds ran out).
    """
    def cond(state):
        _, filled, _, _, r = state
        return (filled < n) & (r < max_rounds)

    def body(state):
        out, filled, nprop, nover, r = state
        kr = jax.random.fold_in(key, r)
        x, f = propose(jax.random.fold_in(kr, 0), pool, *(() if params is None else (params,)))
        u = jax.random.uniform(jax.random.fold_in(kr, 1), (pool,), dtype=FLOAT)
        acc = f > u * fmax
        idx = jnp.where(acc, filled + jnp.cumsum(acc) - 1, n)
        out = out.at[idx].set(x, mode="drop")
        filled = jnp.minimum(filled + jnp.sum(acc), n)
        return out, filled, nprop + pool, nover + jnp.sum(f > fmax), r + 1

    x0, _ = jax.eval_shape(lambda k: propose(k, pool, *(() if params is None else (params,))), key)
    out = jnp.zeros((n,) + x0.shape[1:], dtype=x0.dtype)
    zero = jnp.zeros((), dtype=INT)
    out, filled, nprop, nover, _ = jax.lax.while_loop(cond, body, (out, zero, zero, zero, zero))
    return out, filled, nprop, nover
