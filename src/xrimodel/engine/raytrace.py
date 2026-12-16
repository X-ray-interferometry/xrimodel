"""3-D scenes rendered by ray marching along the line of sight.

Geometry lives in a Cartesian system frame (cm). The observer looks from direction ``n``
(unit vector towards the observer); each sky pixel is a ray ``p(s) = p0 + s n``. Three
kinds of object take part:

* **Opaque bodies** (implicit solids: ``inside(p)``, an outward ``field(p)`` whose
  gradient is the surface normal, and a velocity field). The front-most body hit by a
  ray hides everything behind it. Bodies may emit from their visible surface, here by
  reflecting the light of an illuminating point source, with shadowing by any opaque
  body between the surface and the illuminator.
* **Volumes** (optically thin media with a hydrogen density, an absorbing fraction and
  an emissivity). They emit along the ray in front of the visible surface and absorb
  everything behind them: each emitter gets the absorbing column between itself and the
  observer, so there are no pairwise occlusion rules.
* **Point sources**, visible unless a body lies in front, absorbed by the column in front.

All emitters are reported per ray as observed photon intensities with Doppler factors,
light-travel delays relative to the illuminator, and absorbing columns; pixel maps are
flux-weighted moments of these over sub-pixel rays.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np

from ..units import C_CM_S

jax.config.update("jax_enable_x64", True)


def enable_compilation_cache(path=None, min_compile_time=0.0):
    """Keep JAX's compiled programs on disk, so a new process skips compilation.

    Within a process, ``render`` compiles its ray tracer (~1-2 s) once per scene structure
    and reuses it when only parameter values change (see :func:`reusable_jit`); this
    stores those programs on disk, so a later process rendering a scene of the same
    structure reads them back. ``path`` defaults to
    ``$XDG_CACHE_HOME/xrimodel/jax`` (``~/.cache/xrimodel/jax``). This sets JAX's
    process-wide options, so it also caches the caller's own JAX programs; compilations
    shorter than ``min_compile_time`` seconds are not stored (by default all are: the many
    small ones add ~1 s to a fresh process's first render). Returns the cache directory.
    """
    import os
    from pathlib import Path

    if path is None:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        path = Path(base) / "xrimodel" / "jax"
    path = Path(path).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time))
    return path


_REUSABLE = OrderedDict()  # program text -> compiled runner, least recently used first
_REUSABLE_SIZE = 16
reuse_stats = {"hits": 0, "misses": 0}


def _nested_consts(jaxpr, out):
    """Constants bound inside nested jaxprs (e.g. of an inner jax.jit), which the
    program's text shows without their values."""
    for eqn in jaxpr.eqns:
        stack = list(eqn.params.values())
        while stack:
            v = stack.pop()
            if isinstance(v, jcore.ClosedJaxpr):
                out.extend(v.consts)
                _nested_consts(v.jaxpr, out)
            elif isinstance(v, jcore.Jaxpr):
                _nested_consts(v, out)
            elif isinstance(v, (tuple, list)):
                stack.extend(v)
    return out


def _builtin(c):
    """Whether a closed-over array stays built into the program: a small one of zeros and
    ones (a centre at the origin, a zero velocity, an identity basis). XLA then drops the
    arithmetic it makes trivial, which as arguments cost the tracer ~10%; their values
    become part of the cache key."""
    if np.size(c) > 64:
        return False
    a = np.asarray(c)
    return bool(np.all((a == 0) | (np.abs(a) == 1)))


def _fingerprint(c):
    a = np.asarray(c)
    return a.shape, str(a.dtype), a.tobytes()


def reusable_jit(fn, *example_args):
    """``fn`` compiled for arguments shaped like ``example_args``, reusing an earlier
    compilation when ``fn`` traces to the same program.

    ``jax.jit`` compiles a closure afresh whenever it is a new function object, with the
    arrays it closes over built in as constants; renders build new closures every time.
    Here ``fn`` is traced (cheap), the arrays it closes over are split off as arguments
    (except small ones of zeros and ones, see :func:`_builtin`), and the program is
    compiled once per distinct text: scenes that differ only in array values (positions,
    densities, luminosities, ...) share it. Scalars written into the program as literals
    are part of its text, so a change in one compiles anew (as does any change of shapes
    or structure); the result is the same either way.
    """
    closed, out_shape = jax.make_jaxpr(fn, return_shape=True)(*example_args)
    builtin = [_builtin(c) for c in closed.consts]
    key = (str(closed.jaxpr),
           tuple(_fingerprint(c) if b else None for c, b in zip(closed.consts, builtin)),
           tuple(_fingerprint(c) for c in _nested_consts(closed.jaxpr, [])))
    run = _REUSABLE.get(key)
    if run is None:
        reuse_stats["misses"] += 1
        jaxpr = closed.jaxpr
        fixed = {i: jnp.asarray(c) for i, (c, b) in enumerate(zip(closed.consts, builtin)) if b}

        def program(passed, args):
            it = iter(passed)
            consts = [fixed[i] if i in fixed else next(it) for i in range(len(builtin))]
            return jax.core.eval_jaxpr(jaxpr, consts, *args)

        run = jax.jit(program)
        _REUSABLE[key] = run
        while len(_REUSABLE) > _REUSABLE_SIZE:
            _REUSABLE.popitem(last=False)
    else:
        reuse_stats["hits"] += 1
        _REUSABLE.move_to_end(key)
    passed = [jnp.asarray(c) for c, b in zip(closed.consts, builtin) if not b]
    out_tree = jax.tree.structure(out_shape)

    def call(*args):
        return jax.tree.unflatten(out_tree, run(passed, jax.tree.leaves(args)))

    return call


def doppler(v, n):
    """Special-relativistic Doppler factor g = E_obs / E_emit for velocity v (cm/s)."""
    beta = v / C_CM_S
    b2 = jnp.sum(beta * beta, axis=-1)
    gamma = 1.0 / jnp.sqrt(1.0 - b2)
    return 1.0 / (gamma * (1.0 - jnp.sum(beta * n, axis=-1)))


@dataclass
class RayGeometry:
    """Map sky offsets (cm on the sky plane) to rays in the system frame.

    ``e_a`` and ``e_b`` span the sky plane, ``n`` points to the observer, and
    (e_a, e_b, n) is right-handed. ``origin`` is the system-frame point at sky offset 0.
    Rays run from s = +s_max (nearest the observer) to s = -s_max.
    """

    e_a: np.ndarray
    e_b: np.ndarray
    n: np.ndarray
    origin: np.ndarray
    s_max: float
    n_steps: int

    def points(self, a, b):
        s = jnp.linspace(self.s_max, -self.s_max, self.n_steps)
        p0 = self.origin + a[:, None] * self.e_a + b[:, None] * self.e_b
        return p0[:, None, :] + s[None, :, None] * self.n, s


def first_hit(inside_fn, p0, s, n, n_bisect=24):
    """Front-most crossing of an implicit solid along each ray.

    p0 (R, 3) are the ray origins (s = 0) and s (R, N) the sample positions along each ray,
    descending (front first). Returns (hit, s_hit): whether the ray enters the solid, and
    the crossing refined by bisection.
    """
    ins = inside_fn(p0[:, None, :] + s[..., None] * n)  # (R, N)
    hit = ins.any(axis=1)
    k = jnp.argmax(ins, axis=1)  # first True from the front
    rows = jnp.arange(s.shape[0])
    s_in = s[rows, k]
    s_out = jnp.where(k > 0, s[rows, jnp.maximum(k - 1, 0)], s_in)

    def body(_, lohi):
        lo, hi = lohi  # lo: inside, hi: outside (larger s)
        mid = 0.5 * (lo + hi)
        inside_mid = inside_fn((p0 + mid[:, None] * n)[:, None, :])[:, 0]
        return jnp.where(inside_mid, mid, lo), jnp.where(inside_mid, hi, mid)

    lo, hi = jax.lax.fori_loop(0, n_bisect, body, (s_in, s_out))
    return hit, jnp.where(hit, 0.5 * (lo + hi), -jnp.inf)


def sphere_samples(p0, n, centre, radius, n_samples):
    """Samples (R, n_samples) along each ray across a bounding sphere, front first.

    Rays that miss the sphere get samples at -inf (never inside anything).
    """
    d = centre - p0
    s_c = d @ n
    b2 = jnp.sum(d * d, axis=-1) - s_c**2
    h = jnp.sqrt(jnp.clip(radius**2 - b2, 0.0, None))
    t = jnp.linspace(1.0, -1.0, n_samples)
    s = s_c[:, None] + h[:, None] * t[None, :]
    return jnp.where((b2 < radius**2)[:, None], s, -1e300), s_c, jnp.sqrt(jnp.clip(b2, 0, None))


def slab_samples(p0, n, centre, radius, half_thickness, n_samples, axis=(0.0, 0.0, 1.0)):
    """Samples (R, n_samples) along each ray through the part of a bounding sphere that lies
    within a slab |(p - centre) . axis| <= half_thickness (for thin, disc-like bodies),
    front first."""
    axis = jnp.asarray(axis, dtype=float)
    d = centre - p0
    s_c = d @ n
    b2 = jnp.sum(d * d, axis=-1) - s_c**2
    h = jnp.sqrt(jnp.clip(radius**2 - b2, 0.0, None))
    na = jnp.dot(n, axis)
    na = jnp.where(jnp.abs(na) > 1e-12, na, 1e-12)
    z0 = (p0 - centre) @ axis
    s1, s2 = (half_thickness - z0) / na, (-half_thickness - z0) / na
    lo = jnp.maximum(jnp.minimum(s1, s2), s_c - h)
    hi = jnp.minimum(jnp.maximum(s1, s2), s_c + h)
    t = jnp.linspace(1.0, 0.0, n_samples)
    s = lo[:, None] + (hi - lo)[:, None] * t[None, :]
    return jnp.where(((b2 < radius**2) & (hi > lo))[:, None], s, -1e300)


def sphere_shadowed(p, light, centre, radius):
    """True where the segment from p to a point light passes through a sphere."""
    seg = light - p
    t = jnp.clip(jnp.sum((centre - p) * seg, axis=-1) / jnp.sum(seg * seg, axis=-1), 0.0, 1.0)
    closest = p + t[..., None] * seg
    return jnp.sum((closest - centre) ** 2, axis=-1) < radius**2


def segment_blocked(inside_fns, p_from, p_to, n_samples=48):
    """True where any solid lies on the open segment between p_from and p_to."""
    t = (jnp.arange(n_samples) + 0.5) / n_samples
    q = p_from[:, None, :] + t[None, :, None] * (p_to - p_from)[:, None, :]
    blocked = jnp.zeros(p_from.shape[0], dtype=bool)
    for fn in inside_fns:
        blocked = blocked | fn(q).any(axis=1)
    return blocked


def surface_normal(field_fn, p):
    """Outward unit normal from the gradient of a scalar field (positive outside)."""
    g = jax.vmap(jax.grad(field_fn))(p)
    return g / jnp.linalg.norm(g, axis=-1, keepdims=True)


# reflection law: I = albedo * C * F_irr * mu_i / (mu_i + mu_e), with C chosen so that the
# reflected photon flux at normal incidence equals albedo * F_irr
REFLECTION_C = 1.0 / (2.0 * np.pi * (1.0 - np.log(2.0)))
