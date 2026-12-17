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

import functools
import types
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
reuse_stats = {"hits": 0, "misses": 0, "untraced": 0}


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


def _compiled(closed):
    """A compiled runner ``run(passed, flat_args)`` of a traced program and the constants
    to pass it, shared by every program of the same text."""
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
    return run, [jnp.asarray(c) for c, b in zip(closed.consts, builtin) if not b]


# objects of these packages are taken as they are, by identity: never walked into
_OPAQUE_PACKAGES = frozenset({"jax", "jaxlib", "numpy", "scipy", "builtins", "functools",
                              "math", "ml_dtypes", "opt_einsum", "typing", "abc"})
_SCALARS = (type(None), bool, int, float, complex, str, bytes)


def _opaque(o):
    mod = getattr(type(o), "__module__", "") or ""
    return mod.split(".")[0] in _OPAQUE_PACKAGES


class _Closure:
    """Everything a function reaches through its closure cells, default arguments,
    globals, containers and object attributes, as a signature (structure, code, and the
    values of everything but the arrays) and the arrays it holds, each with every place
    that holds it.

    An array can be lifted out (made an argument of the traced program) when every place
    holding it can be set: a closure cell, a list or dict entry, an attribute, a default,
    a global, or a tuple element of such a place. Floating-point arrays that can be
    lifted are; all other arrays are part of the signature by value."""

    def __init__(self, fn):
        self.tokens, self.arrays, self.places = [], [], []
        self._ids, self._array_ids, self._alive = {}, {}, []
        self._visit(fn, None)
        lift = [all(put is not None for put in pl) and not _builtin(a)
                and np.issubdtype(np.asarray(a).dtype if isinstance(a, np.ndarray) else a.dtype,
                                  np.inexact)
                for a, pl in zip(self.arrays, self.places)]
        self.lifted = [k for k, ok in enumerate(lift) if ok]
        sig = []
        for t in self.tokens:
            if t[0] == "array":
                a = self.arrays[t[1]]
                sig.append(("lifted", np.shape(a), str(jnp.asarray(a).dtype)) if lift[t[1]]
                           else ("value",) + _fingerprint(a))
            else:
                sig.append(t)
        self.signature = tuple(sig)

    def _visit(self, o, put):
        t, tok = type(o), self.tokens.append
        if t in _SCALARS:
            tok((t.__name__, o.hex() if t is float else o))
            return
        if t in (slice, range):
            tok((t.__name__, o.start, o.stop, o.step))
            return
        if isinstance(o, np.generic):
            tok(("scalar", o.dtype.str, o.tobytes()))
            return
        if isinstance(o, (jax.Array, np.ndarray)):
            k = self._array_ids.get(id(o))
            if k is None:
                k = self._array_ids[id(o)] = len(self.arrays)
                self.arrays.append(o)
                self.places.append([])
            self.places[k].append(put)
            tok(("array", k))
            return
        k = self._ids.get(id(o))
        if k is not None:
            tok(("seen", k))
            return
        self._ids[id(o)] = len(self._ids)
        self._alive.append(o)  # ids stay unique while the signature is in use
        if isinstance(o, types.FunctionType) and \
                (o.__module__ or "").split(".")[0] not in _OPAQUE_PACKAGES:
            code = o.__code__
            tok(("function", code))
            for cell in o.__closure__ or ():
                try:
                    v = cell.cell_contents
                except ValueError:
                    tok(("empty cell",))
                    continue
                self._visit(v, _CellPut(cell))
            if o.__defaults__:
                self._visit_tuple(o.__defaults__, _AttrPut(o, "__defaults__"))
            if o.__kwdefaults__:
                self._visit(o.__kwdefaults__, None)
            g = o.__globals__
            for name in code.co_names:
                if name in g and not isinstance(g[name], (types.ModuleType, type)):
                    tok(("global", name))
                    self._visit(g[name], _ItemPut(g, name))
        elif isinstance(o, types.MethodType):
            tok(("method",))
            self._visit(o.__func__, None)
            self._visit(o.__self__, None)
        elif isinstance(o, functools.partial):
            tok(("partial",))
            self._visit(o.func, None)
            self._visit_tuple(o.args, None)
            self._visit(o.keywords, None)
        elif isinstance(o, dict):
            if not all(type(k) in _SCALARS for k in o):
                tok(("object", id(o)))
                return
            tok(("dict", t, tuple(o)))
            for k, v in o.items():
                self._visit(v, _ItemPut(o, k))
        elif isinstance(o, list):
            tok(("list", t, len(o)))
            for i, v in enumerate(o):
                self._visit(v, _ItemPut(o, i))
        elif isinstance(o, tuple):
            self._visit_tuple(o, put)
        elif isinstance(o, (type, types.ModuleType, types.BuiltinFunctionType)) or _opaque(o) \
                or not hasattr(o, "__dict__"):
            tok(("object", id(o)))
        else:
            d = vars(o)
            tok(("instance", t, tuple(d)))
            for k, v in d.items():
                self._visit(v, _AttrPut(o, k))

    def _visit_tuple(self, o, put):
        self.tokens.append(("tuple", type(o), len(o)))
        holder = _TuplePut(o, put) if put is not None else None
        for i, v in enumerate(o):
            self._visit(v, None if holder is None else holder.at(i))

    def substitute(self, values):
        """Put ``values`` in place of the lifted arrays; returns a function undoing it."""
        done = []
        try:
            for k, v in zip(self.lifted, values):
                for put in self.places[k]:
                    put(v)
                    done.append((put, self.arrays[k]))
        except BaseException:
            for put, a in reversed(done):
                put(a)
            raise

        def undo():
            for put, a in reversed(done):
                put(a)
        return undo


class _CellPut:
    def __init__(self, cell):
        self.cell = cell

    def __call__(self, v):
        self.cell.cell_contents = v


class _ItemPut:
    def __init__(self, obj, key):
        self.obj, self.key = obj, key

    def __call__(self, v):
        self.obj[self.key] = v


class _AttrPut:
    def __init__(self, obj, name):
        self.obj, self.name = obj, name

    def __call__(self, v):
        object.__setattr__(self.obj, self.name, v)


class _TuplePut:
    """Element setters of a tuple: each rebuilds the tuple and puts it in its place."""

    def __init__(self, t, put):
        self.t, self.put = t, put

    def at(self, i):
        def put(v):
            items = list(self.t)
            items[i] = v
            self.t = type(self.t)._make(items) if hasattr(self.t, "_make") else type(self.t)(items)
            self.put(self.t)
        return put


_LIFTED = OrderedDict()  # closure signature -> lifted program, or None if it cannot be lifted
_LIFTED_SIZE = 16
_NOT_LIFTABLE = set()  # code objects reached by closures that could not be lifted


def reusable_jit(fn, *example_args):
    """``fn`` compiled for arguments shaped like ``example_args``, reusing an earlier
    compilation when ``fn`` traces to the same program, and an earlier trace when ``fn``
    differs from an earlier function only in the arrays it closes over.

    ``jax.jit`` compiles a closure afresh whenever it is a new function object, with the
    arrays it closes over built in as constants; renders build new closures every time.
    Here the floating-point arrays ``fn`` reaches (through closure cells, defaults,
    globals, containers and attributes) are lifted out as arguments of the traced
    program: tracing puts tracers in their places, so code that reads their values while
    tracing fails, and such a function is traced every time instead. The lifted program
    is kept under a signature of everything else ``fn`` reaches (code, structure, array
    shapes and every other value), so a later function with the same signature skips
    tracing: ``render`` traces only the first scene of each structure. Programs are
    compiled once per distinct text, so scenes that differ only in array values
    (positions, densities, luminosities, ...) share one. Scalars written into the
    program as literals are part of its signature and text, so a change in one traces
    and compiles anew; the result is the same either way.
    """
    graph = _Closure(fn)
    key = (graph.signature, str(jax.tree.structure(example_args)),
           tuple((np.shape(a), str(jnp.asarray(a).dtype)) for a in jax.tree.leaves(example_args)))
    if key in _LIFTED:
        _LIFTED.move_to_end(key)
        entry = _LIFTED[key]
        if entry is not None:
            reuse_stats["untraced"] += 1
    else:
        entry = None
        codes = frozenset(t[1] for t in graph.signature if t[0] == "function")
        if codes not in _NOT_LIFTABLE:
            entry = _lift(graph, fn, example_args)
            if entry is None:
                _NOT_LIFTABLE.add(codes)
        _LIFTED[key] = entry
        while len(_LIFTED) > _LIFTED_SIZE:
            _LIFTED.popitem(last=False)
    if entry is None:
        return _traced(fn, *example_args)
    run, passed, out_tree = entry
    lifted = [jnp.asarray(graph.arrays[k]) for k in graph.lifted]

    def call(*args):
        return jax.tree.unflatten(out_tree, run(passed, lifted + jax.tree.leaves(args)))

    return call


def _lift(graph, fn, example_args):
    """(runner, constants, output structure) of ``fn`` traced with its liftable arrays as
    arguments, or None if tracing reads their values."""
    def program(values, *args):
        undo = graph.substitute(values)
        try:
            return fn(*args)
        finally:
            undo()

    shapes = [jax.ShapeDtypeStruct(np.shape(a), jnp.asarray(a).dtype)
              for a in (graph.arrays[k] for k in graph.lifted)]
    try:
        closed, out_shape = jax.make_jaxpr(program, return_shape=True)(shapes, *example_args)
    except Exception:  # noqa: BLE001 - tracing read a lifted array's value: trace each time
        return None
    run, passed = _compiled(closed)
    return run, passed, jax.tree.structure(out_shape)


def _traced(fn, *example_args):
    """``fn`` traced as it is (its arrays as constants), compiled once per program text."""
    closed, out_shape = jax.make_jaxpr(fn, return_shape=True)(*example_args)
    run, passed = _compiled(closed)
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
