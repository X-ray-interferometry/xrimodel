"""A general 3-D scene: lamps, opaque bodies and optically thin volumes, ray-marched along
the line of sight into SpecMap layers.

The system frame is Cartesian, in the system's ``length_unit``. The observer looks from
n = (0, -sin i, cos i) (``inclination`` i from the frame's z axis); the frame's x axis
lies in the sky plane at position angle ``node_pa`` (East of North) and the frame
origin is at sky offset (``x``, ``y``) uas. (e_x, e_b, n) is right-handed with
e_b = (0, cos i, sin i), so with the z axis towards the observer (i < 90 deg) a
rotation about +z runs counterclockwise on the sky.

What the renderer does, per sky ray (sub-pixel samples of the scene's grid):

* finds the front-most body surface; everything behind it is hidden;
* samples the volumes in front of it (coarse samples along the whole ray, samples
  evenly spaced in the angle seen from each illuminator, which follow the 1/r^2 of its
  light, and fine samples per volume, clustered towards its dense part), giving the
  absorbing column in front of every emitter;
* electron-scatters (and line-reprocesses) the light of every illuminator off every
  volume, with the illuminator's photon flux, light-travel delay, Doppler shift and the
  column and shadows between illuminator and gas; the scattered continuum follows the
  Thomson phase function 3/4 (1 + cos^2 theta) in the angle between the incident light
  and the line of sight, fluorescent lines are isotropic;
* reflects every illuminator off the visible surface (angular law mu_i / (mu_i + mu_e),
  pexmon or approximate templates by emission angle), shadowed by any body on the
  segment to the illuminator (sampled at 48 points);
* adds the bodies' and volumes' own emission.

Columns and shadows *from* each illuminator come from a precomputed spherical grid around
it (log-spaced in radius): the cumulative absorbing column and whether a body has been
crossed. With ``absorb_illumination`` the columns between illuminator and emitter are
added to the emitter's NH (absorbing gas) and NE (all electrons, Klein-Nishina scattering
out of the beam): exact for grey electron scattering, an approximation for reflection,
whose spectrum then ignores the change of the incident shape. Every emitter's NE also
counts the electrons in front of it along the line of sight.

Delays are relative to light emitted at the frame origin and travelling straight to the
observer. Spectra are rest-frame shapes; with D(b, k) = 1 / (gamma (1 - b.k)) the
Doppler factor of a source moving at b seen from direction k, a lamp moving at b_l
appears with G = D(b_l, n) and weight G^3 (band photon flux), and light reprocessed by
gas or a surface moving at b has G = D(b_l, k) (1 - b.k) / (1 - b.n) (k from lamp to
emitter). Weights: steady volume emission D(b, n)^2; scattering D(b_l, k)^3 (1 - b.k)
D(b, n)^2 (the lamp's beaming, the gas's collision rate, aberration); surfaces
D(b_l, k)^3 gamma (1 - b.k) D(b, n)^3; own surface emission D(b, n)^3; moving knots
D(b, n)^3. Ionisation parameters use the illuminators' unabsorbed luminosities.

Each pixel is the sum of rays traced in two passes. The first traces ``supersample`` x
``supersample`` rays per pixel (default 1); pixels where it shows that more rays would
change the result are traced again with ``supersample_max`` x ``supersample_max`` rays
(default 4). Those are pixels where an emitter's brightness varies within the pixel or
bends between its neighbours by more than ``refine_tol`` (relative to the pixel, or for
faint pixels to the emitter's mean), so limbs, edges, shadows and unresolved structure, or
where its Doppler factor changes by more than ``refine_dg`` (line widths in SIGMA come
from the spread across the pixel). Structure that no first-pass ray touches stays
unseen, so the grid should resolve the smallest features. ``supersample_max=None`` (or
not above ``supersample``) traces every pixel uniformly with ``supersample`` rays.
``_last["refined"]`` holds the refined pixels.

Layers: ``<system>_<lamp>`` (point sources), ``<system>_<body>`` (reflection),
``<system>_<volume><k>`` (scattering, split by the column in front of the emission: bin
k of ``nh_bins``, whose NH gives the mean transmission of its light where its columns reach
one absorption depth; a volume that both scatters and has lines puts the lines in
``<system>_<volume>_lines<k>``), ``<system>_<body>_emit`` and ``<system>_<volume>_emit<k>`` (own
emission). With several illuminator groups (lamps, or extended illuminators), reflection
and scattering layers get the group's name: ``<system>_<body>_<group>``. Each layer is
stored on the smallest part of the scene's grid that holds its light (``crop``; undo with
``layer.on_grid(scene.grid)``).

Delays: a pixel of a volume layer sees gas at many depths, so its light arrives with a
spread of delays (the near and far sides of a shell span 0 to 2R/c). Volume layers carry
that distribution per pixel as ``delay_bins`` equal-flux segments (``delay_quantiles``,
see :mod:`xrimodel.format.delays`), traced as a histogram of twice as many bins over
each ray's own delay range: delays never decrease from front to back along a ray, so
the running sum of the samples' weights is their delay distribution. The rays'
histograms become each pixel's segments when ``delay_quantiles`` is first read (by
sampling, transfer functions or writing a file), all column bins of a volume at once, so
renders used only for images and spectra skip it. ``delay_bins=0`` keeps only the mean
delay (``DELAY``). Surfaces keep one delay per pixel.
"""

from __future__ import annotations

import functools
import operator
import warnings
from dataclasses import asdict, dataclass, field, fields, replace
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from ..format.delays import DeferredQuantiles, quantiles_from_hist
from ..format.grid import QuadtreeGrid, RegularGrid, decode_uniq, encode_uniq
from ..format.layers import SpecMapLayer
from ..format.spectra import Spectrum, gaussian_line, sigma_photoabs, tabulated
from ..units import C_CM_S, PC_CM, UAS_PER_RAD
from .primitives import PRIMITIVES, unit_cm
from .raytrace import (
    REFLECTION_C,
    doppler,
    first_hit,
    reusable_jit,
    segment_blocked,
    slab_samples,
    sphere_samples,
    surface_normal,
)
from .spec import build_spectrum

SIGMA_T = 6.6524587e-25
NE_PER_H = 1.2


# --------------------------------------------------------------------------- templates


def reflection_templates(edges, spec: dict, incident: Spectrum, mu_edges):
    """pexmon by emission angle for a power-law or cut-off power-law illuminator (if XSPEC
    models are installed); otherwise one approximate template: the incident spectrum times
    a photoabsorption-limited albedo, plus Fe K-alpha. A spec's ``reflect_as`` stands in
    for it: a power-law or cut-off power-law spec (its pexmon), or tabulated templates,
    ``{"kind": "templates", "mu_edges": [...], "edges": [...], "values": [[...], ...]}``,
    one reflected spectrum per emission-angle bin (only their shapes matter). Either may
    carry ``"albedo": [...]``, a band photon albedo at normal incidence per emission-angle
    bin of the templates returned, which replaces the reflecting body's (``System3D``
    applies it)."""
    spec = spec.get("reflect_as", spec)
    if spec.get("kind") == "templates":
        return ([tabulated(edges, spec["edges"], v, name=f"refl_mu{k}")
                 for k, v in enumerate(spec["values"])], np.asarray(spec["mu_edges"], float))
    if spec.get("kind") in ("powerlaw", "cutoffpl"):
        try:
            from ..adapters.xspec import pexmon_templates

            return pexmon_templates(edges, gamma=float(spec.get("gamma", 2.0)),
                                    fold_e=float(spec.get("e_cut", 150.0)), mu_edges=mu_edges)
        except ImportError:
            pass
    e = incident.centres
    sig_t = NE_PER_H * SIGMA_T
    cont = incident.values * sig_t / (sig_t + sigma_photoabs(e))
    line = gaussian_line(edges, 6.4, 0.02, flux=0.9 * np.interp(6.4, e, cont))
    return [Spectrum(edges, cont + line.values, "refl_approx")], np.array([0.0, 1.0])


def scatter_parts(incident: Spectrum, scatter: float, lines):
    """What a volume sends out per Thomson-scattered incident photon, as
    [(layer suffix, template, photons per scattered photon, Thomson angular law)]: the
    electron-scattered continuum, which follows the Thomson phase function, and the
    fluorescent lines, which are isotropic. A volume with both gets a layer for each."""
    nflux = incident.photon_flux()
    v = np.zeros_like(incident.values)
    for ln in lines:
        v = v + gaussian_line(incident.edges, float(ln["e0"]), float(ln.get("sigma", 0.01)),
                              flux=float(ln["yield"]) * nflux).values
    parts = []
    if float(scatter) > 0:
        parts.append(("", Spectrum(incident.edges, float(scatter) * incident.values, "scattered"),
                      float(scatter), True))
    if lines:
        t = Spectrum(incident.edges, v, "lines")
        parts.append(("_lines" if parts else "", t, t.photon_flux() / nflux, False))
    return parts


# --------------------------------------------------------------------------- component


# parameters used as exponents stay literals: XLA turns x**2 into x*x, but a power with an
# exponent only known at run time costs an exp and a log (the tracer runs ~15% slower)
_LITERAL_PARAMS = frozenset({"index", "beta", "flare"})


def _with_array_params(prim):
    """A copy of a primitive whose float parameters are 0-d arrays and whose tuples of
    numbers are arrays: the closures its ``build`` makes then hold them as array
    constants, which :func:`reusable_jit` passes as arguments, instead of writing them
    into the program as literals (scenes differing in such a parameter then share a
    compiled tracer, and skip tracing)."""
    kw = {}
    for f in fields(prim):
        v = getattr(prim, f.name)
        if f.init and f.name not in _LITERAL_PARAMS and not isinstance(v, bool) and (
                isinstance(v, float) or (isinstance(v, int) and f.type == "float")):
            kw[f.name] = jnp.asarray(float(v))
        elif f.init and isinstance(v, tuple) and v and all(
                isinstance(x, (int, float, np.number)) and not isinstance(x, bool) for x in v):
            kw[f.name] = np.asarray(v, float)  # positions, axes, velocities
    return replace(prim, **kw) if kw else prim


@dataclass(kw_only=True)
class System3D:
    name: str
    length_unit: str | float = "cm"
    mass_msun: float = 1.0  # for length_unit "rg"
    inclination: float = 0.0  # deg
    node_pa: float = 0.0  # deg East of North, of the frame's x axis
    x: float = 0.0  # uas, sky offset of the frame origin
    y: float = 0.0
    nh_ism: float = 0.0
    lamps: list = field(default_factory=list)
    bodies: list = field(default_factory=list)
    volumes: list = field(default_factory=list)
    extent: float | None = None  # half-length of the rays (length units); default: bounds
    n_coarse: int = 128  # samples evenly spaced along each whole ray
    # samples along each ray evenly spaced in the angle seen from each illuminator group
    # (equi-angular: their density follows its 1/r^2)
    n_angular: int = 48
    # samples per ray where there is gas: the samples above only find it (scout), and
    # these are placed over the stretches with gas in proportion to the scout's samples
    # there, so empty space costs nothing (None: use the scout's samples)
    n_march: int | None = None
    # cm^-2, lower edges of the column bins (half a decade: a bin's columns must not span
    # much more, or its soft X-rays come out too faint or too bright)
    nh_bins: tuple = (0.0, 3e20, 1e21, 3e21, 1e22, 3e22, 1e23, 3e23)
    mu_edges: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    absorb_illumination: bool = True
    column_grid: tuple = (48, 96, 128)  # (theta, phi, log r) cells around each illuminator
    supersample: int = 1  # rays per pixel side, first pass
    supersample_max: int | None = 4  # rays per pixel side where the image needs more
    refine_tol: float = 0.05  # relative brightness error that triggers refinement
    refine_dg: float = 1e-4  # Doppler-factor change across a pixel that does
    delay_bins: int = 16  # per-pixel delay distribution of volume layers (0: mean only)
    crop: bool = True  # store each layer only where it has light (layer.on_grid undoes it)
    chunk: int = 4096

    kind: ClassVar[str] = "system3d"

    # ------------------------------------------------------------------ spec

    def to_dict(self):
        def prim(p):
            if not getattr(p, "serialisable", True):
                warnings.warn(f"{p.name}: {type(p).__name__} holds Python functions; the "
                              "ModelSpec records only its name, so this scene cannot be "
                              "rebuilt from the file", stacklevel=3)
                return {"kind": p.kind, "name": p.name, "serialisable": False}
            return {"kind": p.kind, **asdict(p)}

        d = {k: v for k, v in asdict(self).items() if k not in ("lamps", "bodies", "volumes")}
        return {"kind": self.kind, **d, "lamps": [prim(p) for p in self.lamps],
                "bodies": [prim(p) for p in self.bodies],
                "volumes": [prim(p) for p in self.volumes]}

    @classmethod
    def from_dict(cls, d):
        d = {k: v for k, v in d.items() if k != "kind"}
        for key in ("lamps", "bodies", "volumes"):
            for p in d.get(key, []):
                if p.get("serialisable") is False:
                    raise ValueError(f"{p['name']}: a {p['kind']} (custom functions) cannot be "
                                     "rebuilt from the ModelSpec")
            d[key] = [PRIMITIVES[p["kind"]](**{k: v for k, v in p.items() if k != "kind"})
                      for p in d.get(key, [])]
        for key in ("nh_bins", "mu_edges", "column_grid"):
            if key in d:
                d[key] = tuple(d[key])
        return cls(**d)

    # ------------------------------------------------------------------ geometry

    def frame(self):
        inc = np.deg2rad(self.inclination)
        return dict(n=np.array([0.0, -np.sin(inc), np.cos(inc)]),
                    e_a=np.array([1.0, 0.0, 0.0]),
                    e_b=np.array([0.0, np.cos(inc), np.sin(inc)]))

    def sky_axes(self):
        """Unit sky vectors (East, North) of the frame's e_a (x axis) and e_b."""
        pa = np.deg2rad(self.node_pa)
        return np.array([np.sin(pa), np.cos(pa)]), np.array([np.cos(pa), -np.sin(pa)])

    def _extent_cm(self, L, lamps, bodies, volumes):
        if self.extent is not None:
            return float(self.extent) * L
        r = [np.linalg.norm(lp.pos) for lp in lamps]
        for o in list(bodies) + list(volumes):
            r.append(float(np.linalg.norm(np.asarray(o.bound["centre"])) + o.bound["radius"]))
        return 1.05 * max(r) if r else L

    # ------------------------------------------------------------------ rendering

    def render(self, scene):
        try:
            return self._render(scene, array_params=True)
        except (jax.errors.ConcretizationTypeError, TypeError):
            # a primitive branches in Python on one of its parameters inside the traced
            # code: render with them as plain numbers (compiled for this scene alone)
            return self._render(scene, array_params=False)

    def _render(self, scene, array_params):
        names = [p.name for p in list(self.lamps) + list(self.bodies) + list(self.volumes)]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: lamp, body and volume names must be unique: {names}")
        # parameters as 0-d arrays rather than Python floats, so that the compiled tracer
        # takes them as arguments and is reused across scenes that differ only in them
        mass, L = float(self.mass_msun), unit_cm(self.length_unit, float(self.mass_msun))
        prep = _with_array_params if array_params else (lambda p: p)
        if array_params:
            mass, L = jnp.asarray(mass), jnp.asarray(L)
        lamps = [prep(p).build(L, mass) for p in self.lamps]
        bodies = [prep(p).build(L, mass) for p in self.bodies]
        vols = [prep(p).build(L, mass) for p in self.volumes]
        f = self.frame()
        n, e_a, e_b = (jnp.asarray(f[k]) for k in ("n", "e_a", "e_b"))
        u_a, u_b = (jnp.asarray(u) for u in self.sky_axes())
        d_cm = scene.distance_pc * PC_CM
        cm_per_uas = jnp.asarray(d_cm / UAS_PER_RAD)
        x0, y0 = jnp.asarray(float(self.x)), jnp.asarray(float(self.y))
        edges = scene.energy_edges
        S = jnp.asarray(float(self._extent_cm(L, lamps, bodies, vols)))

        inside_fns = tuple(b.inside for b in bodies)

        def any_inside(p):
            out = jnp.zeros(p.shape[:-1], dtype=bool)
            for fn in inside_fns:
                out = out | fn(p)
            return out

        # ---- illuminator groups: lamps, and emitting volumes flagged to illuminate
        rng = np.random.default_rng(0)
        groups = []
        for lp in lamps:
            if not lp.illuminates:
                continue
            sp = build_spectrum(lp.spectrum, edges)
            nph = 4 * np.pi * d_cm**2 * sp.photon_flux()
            groups.append(dict(name=lp.name, spec=lp.spectrum, spectrum=sp, driver=lp.driver,
                               pos=np.asarray(lp.pos)[None, :], vel=np.asarray(lp.vel)[None, :],
                               nph=np.array([float(nph)]),
                               lx=np.array([4 * np.pi * d_cm**2 * sp.energy_flux()])))
        for v in vols:
            em = v.emission
            if not (em and em["illuminates"]):
                continue
            pts, nph = _discretise(v, em, any_inside, rng=np.random.default_rng(em["seed"]))
            sp = build_spectrum(em["spectrum"], edges)
            e_mean = sp.energy_flux() / sp.photon_flux()
            groups.append(dict(name=v.name, spec=em["spectrum"], spectrum=sp,
                               driver=em["driver"], pos=pts,
                               vel=np.asarray(v.velocity(jnp.asarray(pts))), nph=nph,
                               lx=nph * e_mean))
        del rng
        all_pos = jnp.asarray(np.concatenate([g["pos"] for g in groups])) if groups \
            else jnp.zeros((0, 3))
        all_lx = jnp.asarray(np.concatenate([g["lx"] for g in groups])) if groups \
            else jnp.zeros(0)

        # ---- gas: per-volume densities (none inside bodies), absorbing density
        xi_crit = [jnp.asarray(10.0 ** float(v.log_xi_crit)) for v in vols]

        def gas(p):
            excl = any_inside(p)
            nhs = [jnp.where(excl, 0.0, v.density(p)) for v in vols]
            tot = sum(nhs) if nhs else jnp.zeros(p.shape[:-1])
            if any(v.absorption == "xi" for v in vols) and all_pos.shape[0]:
                flux = jnp.zeros_like(tot)
                for k in range(all_pos.shape[0]):
                    flux = flux + all_lx[k] / jnp.maximum(jnp.sum((p - all_pos[k]) ** 2, -1), 1.0)
                xi = flux / (NE_PER_H * jnp.maximum(tot, 1e-30))
            else:
                xi = jnp.zeros_like(tot)
            nabs = jnp.zeros_like(tot)
            # statistical clumps: their absorbing density (in clumps, as a mean), the
            # clumps crossed per unit length, and each volume's column through one clump
            nabs_c, rate = jnp.zeros_like(tot), jnp.zeros_like(tot)
            own = [jnp.zeros_like(tot) for _ in vols]

            def absorbing(v, nh, xc, boost):
                if v.absorption == "neutral":
                    return nh * boost
                if v.absorption == "xi":  # ionised less in the denser gas
                    return nh * boost * xc / (xi / jnp.maximum(boost, 1e-30) + xc)
                return jnp.zeros_like(nh)

            for iv, (v, nh, xc) in enumerate(zip(vols, nhs, xi_crit)):
                st = getattr(v, "clumps", None)
                if st is None:
                    nabs = nabs + absorbing(v, nh, xc, 1.0)
                    continue
                f_v = st["f_vol"]
                if st["ic"] > 0:
                    nabs = nabs + (1 - f_v) * absorbing(v, nh, xc, st["ic"])
                a_c = f_v * absorbing(v, nh, xc, st["hi"])
                if v.absorption != "none":
                    chord = st["chord"](p)
                    nabs_c = nabs_c + a_c
                    rate = rate + jnp.where(nh > 0, f_v / chord, 0.0)
                    own[iv] = a_c / f_v * chord
            return nhs, nabs, NE_PER_H * tot, excl, nabs_c, rate, own

        # ---- column / shadow grids around every illuminator point
        n_th, n_ph, n_r = self.column_grid
        r_min, r_max = 1e-4 * S, 4.0 * S
        th_c = (np.arange(n_th) + 0.5) * np.pi / n_th
        ph_c = (np.arange(n_ph) + 0.5) * 2 * np.pi / n_ph
        r_g = np.geomspace(r_min, r_max, n_r)
        T, P_ = np.meshgrid(th_c, ph_c, indexing="ij")
        dirs = jnp.asarray(np.stack([np.sin(T) * np.cos(P_), np.sin(T) * np.sin(P_), np.cos(T)],
                                    -1).reshape(-1, 3))
        r_j = jnp.asarray(r_g)

        def column_grid(pos):
            pts = pos + dirs[:, None, :] * r_j[None, :, None]
            _, nabs, ne, excl, nabs_c, rate, _ = gas(pts)
            dr = jnp.diff(r_j)

            def wrap(a):
                return jnp.concatenate([a[:, -1:], a, a[:, :1]], axis=1)

            def cum(q):
                seg = 0.5 * (q[:, 1:] + q[:, :-1]) * dr
                c = jnp.concatenate([q[:, :1] * r_j[0], q[:, :1] * r_j[0]
                                     + jnp.cumsum(seg, axis=1)], axis=1)
                return wrap(c.reshape(n_th, n_ph, n_r))

            blk = jax.lax.cummax(excl.astype(float), axis=1).reshape(n_th, n_ph, n_r)
            return jnp.stack([cum(nabs), cum(ne), cum(nabs_c), cum(rate)]), wrap(blk)

        if groups:
            column_grid = reusable_jit(column_grid, jnp.zeros(3))
        grids = [column_grid(jnp.asarray(pp)) for g in groups for pp in g["pos"]]
        # one grid per illuminator point, channels last: (absorbing column, electron
        # column, clumped column, clumps crossed, blocked), so a lookup interpolates all
        # with one set of weights
        ill_grids = jnp.stack([jnp.concatenate([c, b[None]]).transpose(1, 2, 3, 0)
                               for c, b in grids]) if grids else None
        g_slices, k0 = [], 0
        for g in groups:
            g_slices.append(slice(k0, k0 + len(g["nph"])))
            k0 += len(g["nph"])
        dlog = np.log(r_g[1] / r_g[0])
        absorb_illumination = bool(self.absorb_illumination)  # (traced code must not hold self)

        def from_illum(p, pos, illg):
            """(absorbing column, electron column, lit fraction, clumped column, clumps
            crossed) between the illuminator at pos and points p."""
            w = p - pos
            r = jnp.linalg.norm(w, axis=-1)
            th = jnp.arccos(jnp.clip(w[..., 2] / jnp.maximum(r, 1e-30), -1, 1))
            ph = jnp.mod(jnp.arctan2(w[..., 1], w[..., 0]), 2 * np.pi)
            c = [th / np.pi * n_th - 0.5, ph / (2 * np.pi) * n_ph + 0.5,
                 jnp.log(jnp.maximum(r, r_min) / r_min) / dlog]
            # trilinear interpolation, edges clamped (as map_coordinates, order=1,
            # mode="nearest"), of all three channels at once
            idx, frac = [], []
            for ci, size in zip(c, illg.shape[:3]):
                lo = jnp.floor(ci)
                i0 = lo.astype(jnp.int32)
                idx.append((jnp.clip(i0, 0, size - 1), jnp.clip(i0 + 1, 0, size - 1)))
                frac.append((ci - lo)[..., None])
            (t0, t1), (p0_, p1_), (r0, r1) = idx
            ft, fp, fr = frac

            def plane(ir):
                return ((1 - ft) * ((1 - fp) * illg[t0, p0_, ir] + fp * illg[t0, p1_, ir])
                        + ft * ((1 - fp) * illg[t1, p0_, ir] + fp * illg[t1, p1_, ir]))

            inner = plane(r0)
            cols = (1 - fr) * inner[..., :4] + fr * plane(r1)[..., :4]
            col, cole = cols[..., 0], cols[..., 1]
            colc, lam = jnp.maximum(cols[..., 2], 0.0), jnp.maximum(cols[..., 3], 0.0)
            # shadow from the node at or inside the point's radius (towards the
            # illuminator), so gas just in front of a lit surface is not darkened
            lit = jnp.clip(1.0 - inner[..., 4], 0.0, 1.0)
            col, cole = jnp.maximum(col, 0.0), jnp.maximum(cole, 0.0)
            if not absorb_illumination:
                col, cole = jnp.zeros_like(col), jnp.zeros_like(cole)
                colc, lam = jnp.zeros_like(colc), jnp.zeros_like(lam)
            return col, cole, lit, colc, lam

        # ---- templates and per-(object, group) constants
        mu_edges = np.asarray(self.mu_edges, float)
        refl = [[reflection_templates(edges, g["spec"], g["spectrum"], mu_edges)
                 if b.reflection == "neutral" else ([g["spectrum"]], np.array([0.0, 1.0]))
                 for g in groups] for b in bodies]
        scat = [[scatter_parts(g["spectrum"], v.scatter, v.lines) for g in groups]
                for v in vols]
        albedo = jnp.asarray([b.albedo if b.reflection else 0.0 for b in bodies] or [0.0])
        scattering = [float(v.scatter) > 0 or bool(v.lines) for v in vols]
        nh_bins = jnp.asarray(self.nh_bins, dtype=float)
        nb = nh_bins.size
        # Each column bin keeps its light's mean transmission exp(-sig N) rather than its
        # mean column, since <exp(-sig N)> >= exp(-sig <N>): the mean column makes soft
        # X-rays too faint wherever columns vary. The reference cross-section sig puts the
        # bin's lower edge at one absorption depth, where the bin's spread of columns
        # starts to matter; NH is the column with that transmission. Stored relative to
        # the bin's lower edge, so it never underflows.
        nh_lo = np.asarray(self.nh_bins, float)
        if nh_lo.size == 1:
            ref = np.array([1e22])
        elif nh_lo.size == 2:
            ref = np.array([nh_lo[1] / 10.0, nh_lo[1]])
        else:  # the first bin (from 0) as if it started a bin's width below the second
            ref = np.concatenate([[nh_lo[1] ** 2 / nh_lo[2]], nh_lo[1:]])
        nh_sig = 1.0 / ref

        def transmission(col):
            """exp(-sig_k (col - lower edge of k)) of each sample, k its column bin."""
            kb = jnp.clip(jnp.searchsorted(nh_bins, col, side="right") - 1, 0, nb - 1)
            return jnp.exp(-jnp.asarray(nh_sig)[kb] * (col - nh_bins[kb]))

        stat = any(getattr(v, "clumps", None) is not None and v.absorption != "none"
                   for v in vols)
        sig_b = jnp.asarray(nh_sig)

        def col_weights(col, colc=None, lam=None, own=None, mu=None):
            """(P, PT), (R, N, nb) each: the share of each sample's light in each column
            bin, and that times its transmission there (as ``transmission``).

            With statistical clumps the column is col, plus a Poisson number (mean lam)
            of clumps' columns (colc / lam each), plus, for light from inside a clump (a
            chord's column, own), its way through that clump. The Poisson count is taken
            at two points: no clump (probability exp(-lam)), or the mean count given at
            least one. Light leaves its own clump from a depth uniform through it; light
            scattered there also came in, through the same face when turned back
            (probability (1 - mu) / 2: depth z both ways, so a column uniform over two
            chords' worth), else through the whole clump (one chord). Each part spreads
            over the bins exactly (uniform columns have closed forms)."""
            if not stat or colc is None:
                kb = jnp.clip(jnp.searchsorted(nh_bins, col, side="right") - 1, 0, nb - 1)
                P = jax.nn.one_hot(kb, nb)
                return P, P * transmission(col)[..., None]
            f32 = jnp.float32  # shares and transmissions need no more; float64 is slow
            lo_e = nh_bins.astype(f32)
            hi_e = jnp.concatenate([nh_bins[1:], jnp.array([jnp.inf])]).astype(f32)
            sig = sig_b.astype(f32)
            lam = jnp.maximum(lam, 0.0)
            p0 = jnp.exp(-lam)
            n1 = jnp.where(lam > 0, colc / jnp.maximum(lam, 1e-30), 0.0)
            k1 = jnp.where(lam > 1e-6, lam / jnp.maximum(-jnp.expm1(-lam), 1e-30), 1.0)

            def spread(c, width):
                """Shares and transmissions of columns uniform over [c, c + width]."""
                c, width = c[..., None].astype(f32), width[..., None].astype(f32)
                a = jnp.maximum(c, lo_e)
                b = jnp.minimum(c + width, hi_e)
                span = jnp.maximum(b - a, 0.0)
                wide = width > 1e-6 * jnp.maximum(c, 1e18)
                Pu = jnp.where(wide, span / jnp.maximum(width, 1e-30), 0.0)
                Tu = jnp.where(wide, jnp.exp(-sig * (a - lo_e)) * -jnp.expm1(-sig * span)
                               / (sig * jnp.maximum(width, 1e-30)), 0.0)
                # a column of no width: its own bin
                hit = (c >= lo_e) & (c < hi_e)
                Pd = jnp.where(hit, 1.0, 0.0)
                Td = jnp.where(hit, jnp.exp(-sig * (c - lo_e)), 0.0)
                return jnp.where(wide, Pu, Pd), jnp.where(wide, Tu, Td)

            if own is None:
                own = jnp.zeros_like(col)
            parts = []  # (weight, column start, width)
            for wk, ck in ((p0, col), (1.0 - p0, col + k1 * n1)):
                if mu is None:
                    parts.append((wk, ck, own))
                else:
                    same = 0.5 * (1.0 - mu)
                    parts += [(wk * same, ck, 2.0 * own), (wk * (1.0 - same), ck + own,
                                                           jnp.zeros_like(own))]
            P = T = 0.0
            for wk, ck, wd in parts:
                Pk, Tk = spread(ck, wd)
                wk = wk[..., None].astype(f32)
                P, T = P + wk * Pk, T + wk * Tk
            return P.astype(col.dtype), T.astype(col.dtype)

        def binned(w, bw, qs):
            """Sum over samples of w * q for each q, per column bin: (R, nb, len(qs)).
            bw from col_weights; a q of None is the transmission."""
            P, T = bw
            return jnp.stack([jnp.einsum("rnb,rn->rb", T if q is None else P,
                                         w if q is None else w * q) for q in qs], -1)

        nd = 2 * int(self.delay_bins)  # traced at twice the stored resolution
        unit_d = jnp.linspace(0.0, 1.0, nd + 1)

        def delay_range(tau, half, on, lo, hi):
            """Running earliest and latest delay (R,) of the samples ``on`` of each ray,
            each spanning tau +- half."""
            return (jnp.minimum(lo, jnp.min(jnp.where(on, tau - half, jnp.inf), axis=1)),
                    jnp.maximum(hi, jnp.max(jnp.where(on, tau + half, -jnp.inf), axis=1)))

        def finite_range(lo, hi):
            ok = hi >= lo
            lo = jnp.where(ok, lo, 0.0)
            return lo, jnp.where(ok, hi, lo)

        def delay_hist(ws, bw, tau, lo, hi, knots=None):
            """Weights ``ws`` per column bin and delay bin (nd equal bins over each ray's
            [lo, hi]): [(R, nb, nd)]. Along a ray the delay from one source point never
            decreases from front to back, so the running sum of the weights is the delay
            CDF. Each sample's weight belongs to its own segment of the ray, between the
            midpoints to its neighbours, so the CDF is pinned at those midpoints (delays
            halfway between samples) and is linear in between; it is read at the bin edges
            by binary search."""
            oh = bw[0]  # (R, N, nb)
            if knots is not None:
                # each sample's own segment (delays at its ends: knots (R, N, 2)), with
                # empty gaps between them that hold no weight
                ws = [jnp.stack([w, jnp.zeros_like(w)], -1).reshape(w.shape[0], -1)[:, :-1]
                      for w in ws]
                oh = jnp.repeat(oh, 2, axis=1)[:, :-1]
                knots = jax.lax.cummax(knots.reshape(knots.shape[0], -1), axis=1)
            else:
                knots = jnp.concatenate([tau[:, :1], 0.5 * (tau[:, 1:] + tau[:, :-1]),
                                         tau[:, -1:]], 1)  # (R, N + 1): segment ends
            nsamp = knots.shape[1] - 1
            width = jnp.maximum(hi - lo, 1e-9 * (1.0 + jnp.abs(lo)))
            e = lo[:, None] + width[:, None] * unit_d  # (R, nd + 1)
            i1 = jnp.clip(jax.vmap(jnp.searchsorted)(knots, e), 1, nsamp)
            i0 = i1 - 1
            k0 = jnp.take_along_axis(knots, i0, 1)
            k1 = jnp.take_along_axis(knots, i1, 1)
            fr = jnp.clip((e - k0) / jnp.where(k1 > k0, k1 - k0, 1.0), 0.0, 1.0)[..., None]
            out = []
            for w in ws:
                wb = oh * w[..., None]
                cw = jnp.concatenate([jnp.zeros_like(wb[:, :1]), jnp.cumsum(wb, axis=1)], 1)
                c0 = jnp.take_along_axis(cw, i0[..., None], 1)
                c = c0 + fr * (jnp.take_along_axis(cw, i1[..., None], 1) - c0)
                # every sample's weight lands: strays go into the end bins
                c = c.at[:, 0].set(0.0).at[:, -1].set(cw[:, -1])
                out.append(jnp.swapaxes(jnp.diff(c, axis=1), 1, 2))
            return out

        n_c = self.n_coarse
        n_ang = int(self.n_angular)
        # each illuminator group's photon-weighted centre: equi-angular samples about it
        ill_centres = [np.sum(g["pos"] * g["nph"][:, None], 0) / np.sum(g["nph"]) for g in groups]

        def dl(bl, k):
            """Doppler factor of an illuminator moving at bl (units of c) towards k."""
            return 1.0 / (jnp.sqrt(1.0 - jnp.sum(bl * bl)) * (1.0 - jnp.sum(bl * k, -1)))

        n_m = int(self.n_march or 0)

        def marched(s_sc, ds_sc, occ):
            """n_m samples per ray over the scout's segments with gas (occ), each such
            segment taking an equal share (so their density follows the scout's), at the
            centres of equal parts of the segments: s (descending), ds, and (s at the front
            end, s at the back end) of each sample's part."""
            edges = jnp.concatenate([s_sc[:, :1], 0.5 * (s_sc[:, 1:] + s_sc[:, :-1]),
                                     s_sc[:, -1:]], 1)  # (R, N + 1), descending
            # with a segment either side: gas between a scout sample with it and one
            # without may reach to either, so both segments are covered
            occ = occ | jnp.pad(occ[:, 1:], ((0, 0), (0, 1))) | jnp.pad(occ[:, :-1], ((0, 0), (1, 0)))
            cw = jnp.cumsum(occ.astype(float), 1)
            tot = cw[:, -1]
            u = (jnp.arange(n_m) + 0.5) / n_m * tot[:, None]  # (R, n_m)
            i = jnp.clip(jax.vmap(lambda a, v: jnp.searchsorted(a, v, side="right"))(cw, u), 0,
                         s_sc.shape[1] - 1)
            f = u - (jnp.take_along_axis(cw, i, 1) - 1.0)  # in [0, 1) through segment i
            top, bot = jnp.take_along_axis(edges, i, 1), jnp.take_along_axis(edges, i + 1, 1)
            share = (tot / n_m)[:, None]  # of a segment, per sample
            s_new = top - f * (top - bot)
            ds_new = jnp.where(tot[:, None] > 0, jnp.take_along_axis(ds_sc, i, 1) * share, 0.0)
            half = 0.5 * jnp.minimum(share, 1.0) * (top - bot)
            return s_new, ds_new, (s_new + half, s_new - half)

        def trace(xs, ys, ill_grids):
            sx, sy = (xs - x0) * cm_per_uas, (ys - y0) * cm_per_uas
            p0 = ((sx * u_a[0] + sy * u_a[1])[:, None] * e_a
                  + (sx * u_b[0] + sy * u_b[1])[:, None] * e_b)
            R = xs.size
            out = {}

            # -- bodies: front-most surface
            if bodies:
                hits = []
                for b in bodies:
                    bd = b.bound
                    if bd["kind"] == "slab":
                        sb = slab_samples(p0, n, bd["centre"], bd["radius"], bd["half"], bd["n"],
                                          axis=bd["axis"])
                    else:
                        sb, _, _ = sphere_samples(p0, n, bd["centre"], bd["radius"], bd["n"])
                    hits.append(first_hit(b.inside, p0, sb, n))
                s_hit = jnp.stack([h[1] for h in hits], -1)
                which = jnp.argmax(s_hit, axis=-1)
                s_front = jnp.max(s_hit, axis=-1)
                any_hit = jnp.any(jnp.stack([h[0] for h in hits], -1), axis=-1)
            else:
                which = jnp.zeros(R, dtype=int)
                s_front = jnp.full(R, -jnp.inf)
                any_hit = jnp.zeros(R, dtype=bool)

            # -- ray samples: coarse over the whole ray, fine per volume
            parts = [jnp.broadcast_to(jnp.linspace(S, -S, n_c), (R, n_c))]
            names = [b.name for b in bodies]
            for v in vols:
                nf = v.n_fine
                if v.sampling == "uniform" or v.refine is None:
                    sv, _, _ = sphere_samples(p0, n, v.bound["centre"], v.bound["radius"], nf)
                    parts.append(jnp.where(sv < -1e299, S, sv))
                    continue
                rf = v.refine
                _, s_c, b_imp = sphere_samples(p0, n, rf["centre"], rf["radius"], 2)
                half = jnp.sqrt(jnp.clip(rf["radius"] ** 2 - b_imp**2, 0.0, None))
                if rf["body"] in names:
                    on_body = any_hit & (which == names.index(rf["body"]))
                else:
                    on_body = jnp.zeros(R, dtype=bool)
                anchor = jnp.where(on_body, s_front, s_c)
                t2 = (jnp.arange(1, nf + 1) / nf) ** 2
                s_fwd = anchor[:, None] + (s_c + half - anchor)[:, None] * t2[None, :]
                s_bwd = anchor[:, None] - jnp.where(on_body, 0.0, anchor - (s_c - half))[:, None] \
                    * t2[None, :]
                parts += [s_fwd, s_bwd, anchor[:, None]]
            if n_ang:
                # equi-angular samples (Kulla & Fajardo 2012): uniform in the angle seen
                # from the illuminator, so their density along the ray follows its 1/r^2
                u_ang = (jnp.arange(n_ang) + 0.5) / n_ang
                for gc in ill_centres:
                    d_c = gc - p0
                    s_l = d_c @ n
                    h_l = jnp.sqrt(jnp.maximum(jnp.sum(d_c * d_c, -1) - s_l**2, (1e-9 * S) ** 2))
                    th_a, th_b = jnp.arctan((-S - s_l) / h_l), jnp.arctan((S - s_l) / h_l)
                    th = th_a[:, None] + (th_b - th_a)[:, None] * u_ang[None, :]
                    parts.append(s_l[:, None] + h_l[:, None] * jnp.tan(th))
            s_all = -jnp.sort(-jnp.clip(jnp.concatenate(parts, 1), -S, S), 1)
            ds = 0.5 * (jnp.concatenate([s_all[:, :1], s_all[:, :-1]], 1)
                        - jnp.concatenate([s_all[:, 1:], s_all[:, -1:]], 1))
            p = p0[:, None, :] + s_all[..., None] * n
            seg = None  # each sample's segment of the ray (s at its ends), if not adjacent
            if n_m:
                # the scout only asks where there is gas (densities alone)
                has_gas = sum(v.density(p) for v in vols) > 0 if vols else \
                    jnp.zeros(s_all.shape, bool)
                s_all, ds, seg = marched(s_all, ds, (s_all > s_front[:, None]) & has_gas)
                p = p0[:, None, :] + s_all[..., None] * n
            nhs, nabs, ne, excl, nabs_c, rate, own = gas(p)
            front = s_all > s_front[:, None]
            if n_m:
                front = (ds > 0) & (s_all > s_front[:, None])

            def tau_at(pos, sv):
                """Delay of light from pos scattered at s = sv along each ray."""
                w = p0[:, None, :] + sv[..., None] * n - pos
                return (jnp.linalg.norm(w, axis=-1) - jnp.sum(w * n, -1)) / C_CM_S \
                    - jnp.dot(pos, n) / C_CM_S
            col_f = jnp.cumsum(nabs * ds, axis=1) - nabs * ds
            ne_f = jnp.cumsum(ne * ds, axis=1) - ne * ds
            # statistical clumps in front: their column, and how many are crossed
            colc_f = jnp.cumsum(nabs_c * ds, axis=1) - nabs_c * ds
            lam_f = jnp.cumsum(rate * ds, axis=1) - rate * ds
            scat_nh = [nh for nh, on in zip(nhs, scattering) if on]
            out["tau_es"] = jnp.sum(jnp.where(front, NE_PER_H * SIGMA_T * sum(scat_nh) * ds, 0.0),
                                    axis=1) if scat_nh else jnp.zeros(R)
            tau_o = -jnp.sum(p * n, -1) / C_CM_S

            # -- volumes: scattering of each illuminator group
            for iv, v in enumerate(vols):
                nh = nhs[iv]
                if scattering[iv]:
                    vel = v.velocity(p)
                    beta = vel / C_CM_S
                    bn = 1 - jnp.sum(beta * n, -1)
                    d_out = doppler(vel, n)
                    for ig, g in enumerate(groups):
                        sl = g_slices[ig]
                        parts = [(boost, thomson) for _, _, boost, thomson in scat[iv][ig]]
                        xk = (jnp.asarray(g["pos"]), jnp.asarray(g["vel"]) / C_CM_S,
                              jnp.asarray(g["nph"]), ill_grids[sl])
                        lo = hi = None
                        if nd:
                            # delays never decrease from front to back along a ray, so
                            # the first and last samples with gas bound them
                            on = front & (nh > 0)
                            ends = jnp.stack([jnp.argmax(on, 1),
                                              on.shape[1] - 1 - jnp.argmax(on[:, ::-1], 1)], 1)
                            p_e = jnp.take_along_axis(p, ends[..., None], 1)  # (R, 2, 3)
                            ds_e = jnp.take_along_axis(ds, ends, 1)
                            on_e = jnp.broadcast_to(jnp.any(on, 1)[:, None], ends.shape)

                            def rstep(c, xk, p_e=p_e, ds_e=ds_e, on_e=on_e):
                                pos = xk[0]
                                w = p_e - pos
                                dk = jnp.linalg.norm(w, axis=-1)
                                wn = jnp.sum(w * n, -1)
                                tau = (dk - wn) / C_CM_S - jnp.dot(pos, n) / C_CM_S
                                half = 0.5 * (1.0 - wn / jnp.maximum(dk, 1.0)) * ds_e / C_CM_S
                                return delay_range(tau, half, on_e, *c), None

                            (lo, hi), _ = jax.lax.scan(
                                rstep, (jnp.full(R, jnp.inf), jnp.full(R, -jnp.inf)), xk)
                            lo, hi = finite_range(lo, hi)
                            out[f"drng:scat:{iv}:{ig}"] = jnp.stack([lo, hi], -1)

                        def step(acc, xk, nh=nh, beta=beta, bn=bn, parts=parts, d_out=d_out,
                                 lo=lo, hi=hi, own_v=own[iv]):
                            pos, bl, nphk, illg = xk
                            w = p - pos
                            dk = jnp.linalg.norm(w, axis=-1)
                            col_in, ne_in, lit, colc_in, lam_in = from_illum(p, pos, illg)
                            fl = nphk / (4 * np.pi * jnp.maximum(dk, 1.0) ** 2) * lit
                            k_in = w / jnp.maximum(dk, 1.0)[..., None]
                            d_in = dl(bl, k_in)
                            bk = 1 - jnp.sum(beta * k_in, -1)
                            gw = d_in * bk / bn
                            eta = NE_PER_H * nh * SIGMA_T * fl / (4 * np.pi)
                            ww = jnp.where(front, eta * d_in**3 * bk * d_out**2 * ds, 0.0)
                            # Thomson phase function in the scattering angle between the
                            # incident direction and the line of sight (frame of the scene:
                            # aberration by the gas's motion is a correction of order v/c)
                            mu_s = jnp.sum(k_in * n, -1)
                            phase = 0.75 * (1.0 + mu_s * mu_s)
                            tau = (dk - jnp.sum(w * n, -1)) / C_CM_S - jnp.dot(pos, n) / C_CM_S
                            col = col_f + col_in
                            bw = col_weights(col, colc_f + colc_in, lam_f + lam_in, own_v, mu_s)
                            qs = (jnp.ones_like(gw), gw, gw**2, tau, None, ne_f + ne_in)
                            ws = [ww * boost * (phase if thomson else 1.0)
                                  for boost, thomson in parts]
                            sums = tuple(a + binned(w, bw, qs) for a, w in zip(acc[0], ws))
                            if not nd:
                                return (sums, ()), None
                            kn = None
                            if seg is not None:
                                kn = jnp.stack([tau_at(pos, sg) for sg in seg], -1)
                            hs = delay_hist(ws, bw, tau, lo, hi, kn)
                            return (sums, tuple(a + h for a, h in zip(acc[1], hs))), None

                        init = (tuple(jnp.zeros((R, nb, 6)) for _ in parts),
                                tuple(jnp.zeros((R, nb, nd)) for _ in parts) if nd else ())
                        (accs, hists), _ = jax.lax.scan(step, init, xk)
                        for ip, acc in enumerate(accs):
                            out[f"scat:{iv}:{ig}:{ip}"] = acc
                        for ip, h in enumerate(hists):  # shapes need no float64
                            out[f"dly:scat:{iv}:{ig}:{ip}"] = h.astype(jnp.float32)
                em = v.emission
                if em:
                    jc, jk = em["j"](p)
                    jc, jk = jnp.where(excl, 0.0, jc), jnp.where(excl, 0.0, jk)
                    gv = doppler(v.velocity(p), n)
                    ww = jnp.where(front, (jc * gv**2 + jk * gv**3) * ds, 0.0)
                    bw_e = col_weights(col_f, colc_f, lam_f, own[iv])
                    out[f"vemit:{iv}"] = binned(ww, bw_e, (jnp.ones_like(gv), gv, gv**2, tau_o,
                                                           None, ne_f))
                    if nd:
                        half = 0.5 * ds / C_CM_S
                        inf = jnp.full(R, jnp.inf)
                        lo, hi = finite_range(*delay_range(tau_o, half, ww > 0, inf, -inf))
                        out[f"drng:vemit:{iv}"] = jnp.stack([lo, hi], -1)
                        kn = None if seg is None else jnp.stack(
                            [-(p0 @ n)[:, None] / C_CM_S - sg / C_CM_S for sg in seg], -1)
                        out[f"dly:vemit:{iv}"] = \
                            delay_hist([ww], bw_e, tau_o, lo, hi, kn)[0].astype(jnp.float32)

            # -- surfaces: reflection of each illuminator group, own emission
            if bodies:
                ph = p0 + jnp.where(any_hit, s_front, 0.0)[:, None] * n
                nrm = jnp.zeros_like(ph)
                vel_s = jnp.zeros_like(ph)
                for ib, b in enumerate(bodies):
                    sel = (any_hit & (which == ib))[:, None]
                    nrm = jnp.where(sel, surface_normal(b.field, ph), nrm)
                    vel_s = jnp.where(sel, b.velocity(ph), vel_s)
                nrm = jnp.nan_to_num(nrm)
                mu_e = jnp.sum(nrm * n, -1)
                g_s = doppler(vel_s, n)
                b_s = vel_s / C_CM_S
                gam_s = 1.0 / jnp.sqrt(1.0 - jnp.sum(b_s * b_s, -1))
                bn_s = 1 - jnp.sum(b_s * n, -1)
                col_s = jnp.sum(jnp.where(front, nabs * ds, 0.0), axis=1)
                colc_s = jnp.sum(jnp.where(front, nabs_c * ds, 0.0), axis=1)
                ne_s = jnp.sum(jnp.where(front, ne * ds, 0.0), axis=1)
                vis = any_hit & (mu_e > 0)
                mu_c = jnp.clip(mu_e, 1e-6, 1.0)
                tau_s0 = -jnp.sum(ph * n, -1) / C_CM_S
                p_off = ph + nrm * (1e-6 * S)
                alb = albedo[which]
                for ig, g in enumerate(groups):
                    sl = g_slices[ig]

                    def sstep(acc, xk):
                        pos, bl, nphk, illg = xk
                        to_c = pos - ph
                        dist = jnp.linalg.norm(to_c, axis=-1)
                        mu_i = jnp.sum(nrm * to_c, -1) / dist
                        k_in = -to_c / jnp.maximum(dist, 1.0)[:, None]
                        d_in = dl(bl, k_in)
                        bk = 1 - jnp.sum(b_s * k_in, -1)
                        gr = d_in * bk / bn_s
                        lit = ~segment_blocked(inside_fns, p_off, jnp.broadcast_to(pos, ph.shape))
                        col_in, ne_in, _, colc_in, _ = from_illum(ph, pos, illg)
                        ok = vis & lit & (mu_i > 0)
                        i_r = jnp.where(ok, alb * REFLECTION_C * nphk / (4 * np.pi * dist**2)
                                        * mu_i / (mu_i + mu_c), 0.0)
                        w = jnp.nan_to_num(i_r) * d_in**3 * gam_s * bk * g_s**3
                        tau = (dist + jnp.sum(to_c * n, -1)) / C_CM_S - jnp.dot(pos, n) / C_CM_S
                        # surfaces keep a mean column (one per pixel), so clumps count
                        # with theirs, as placed clumps do (their spread is lost)
                        col = col_s + col_in + colc_s + colc_in
                        return acc + jnp.stack([w, w * gr, w * gr**2, w * tau, w * col,
                                                w * mu_c, w * (ne_s + ne_in)], -1), None

                    xk = (jnp.asarray(g["pos"]), jnp.asarray(g["vel"]) / C_CM_S,
                          jnp.asarray(g["nph"]), ill_grids[sl])
                    acc, _ = jax.lax.scan(sstep, jnp.zeros((R, 7)), xk)
                    out[f"refl:{ig}"] = acc
                for ib, b in enumerate(bodies):
                    if b.emission:
                        i_e = jnp.where(vis & (which == ib), b.emission["intensity"](ph), 0.0)
                        w = i_e * g_s**3
                        out[f"bemit:{ib}"] = jnp.stack([w, w * g_s, w * g_s**2, w * tau_s0,
                                                        w * (col_s + colc_s), w * mu_c,
                                                        w * ne_s], -1)
                out["which"] = jnp.where(any_hit, which, -1)
            return out

        # ---- trace sub-pixel rays over the grid, in chunks
        grid = scene.grid
        xc, yc = grid.centres()
        size = grid.sizes()
        npix = grid.n
        ex = jnp.zeros(self.chunk)
        traced = []  # the compiled tracer, made on first use

        def trace_rays(rx, ry):
            if not traced:
                traced.append(reusable_jit(trace, ex, ex, ill_grids))
            chunks = []
            for i0 in range(0, rx.size, self.chunk):
                m = min(self.chunk, rx.size - i0)
                pad = self.chunk - m
                xs = np.pad(rx[i0:i0 + m], (0, pad), mode="edge")
                ys = np.pad(ry[i0:i0 + m], (0, pad), mode="edge")
                o = traced[0](jnp.asarray(xs), jnp.asarray(ys), ill_grids)
                chunks.append({k: np.asarray(v)[:m] for k, v in o.items()})
            return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}

        def sub_rays(pixels, ss):
            """ss x ss rays on a regular sub-grid of each pixel: x, y, pixel, sr per ray."""
            uu = (np.arange(ss) + 0.5) / ss - 0.5
            du, dv = (m.ravel() for m in np.meshgrid(uu, uu))
            sz = size[pixels]
            return ((xc[pixels][:, None] + du[None, :] * sz[:, None]).ravel(),
                    (yc[pixels][:, None] + dv[None, :] * sz[:, None]).ravel(),
                    np.repeat(pixels, ss * ss), np.repeat((sz / ss / UAS_PER_RAD) ** 2, ss * ss))

        ss0 = self.supersample
        rx, ry, ray_pix, area = sub_rays(np.arange(npix), ss0)
        res = trace_rays(rx, ry) if rx.size else {}
        refined = np.zeros(npix, bool)
        if res and self.supersample_max and self.supersample_max > ss0:
            refined = _needs_refinement(res, grid, ss0, self.refine_tol, self.refine_dg)
            if refined.any():
                rx2, ry2, pix2, area2 = sub_rays(np.flatnonzero(refined), self.supersample_max)
                res2 = trace_rays(rx2, ry2)
                keep = ~refined[ray_pix]
                res = {k: np.concatenate([v[keep], res2[k]]) for k, v in res.items()}
                ray_pix = np.concatenate([ray_pix[keep], pix2])
                area = np.concatenate([area[keep], area2])
        # rays grouped by pixel, for pixel sums
        order = np.argsort(ray_pix, kind="stable")
        res = {k: v[order] for k, v in res.items()}
        area = area[order]
        starts = np.searchsorted(ray_pix[order], np.arange(npix))

        tau_max = float(res["tau_es"].max()) if res else 0.0
        if tau_max > 0.3:
            warnings.warn(f"{self.name}: electron-scattering optical depth along some rays is "
                          f"{tau_max:.2g}; the single-scattering, optically thin treatment "
                          "is inaccurate above ~0.3", stacklevel=3)

        def pix(v):
            return np.add.reduceat(v, starts, axis=0)

        layers = []
        multi = len(groups) > 1

        ray_px = np.searchsorted(starts, np.arange(order.size), side="right") - 1
        n_rays = np.diff(np.append(starts, order.size))
        shared = n_rays[ray_px] > 1  # rays of pixels traced with several
        shared_px = np.flatnonzero(n_rays > 1)
        shared_starts = np.searchsorted(ray_px[shared], shared_px)

        def pix_sparse(v):
            """``pix`` for arrays mostly of pixels with one ray: only the others are summed."""
            out = np.zeros((npix,) + v.shape[1:], v.dtype)
            out[ray_px[~shared]] = v[~shared]
            if shared_px.size:
                out[shared_px] = np.add.reduceat(v[shared], shared_starts, axis=0)
            return out

        def pixel_delays(hist, ranges):
            """Each pixel's delay histogram (npix, nb, nd) on nd equal bins over the
            [lo, hi] (npix,) of its rays, weighted by their areas. Rays of one pixel
            differ in range, so in pixels of several rays each is moved onto the
            pixel's bins first."""
            lo_r, hi_r = ranges[:, 0], ranges[:, 1]
            lit = hist.sum(axis=(1, 2)) > 0
            lo = np.minimum.reduceat(np.where(lit, lo_r, np.inf), starts)
            hi = np.maximum.reduceat(np.where(lit, hi_r, -np.inf), starts)
            ok = hi >= lo
            lo, hi = np.where(ok, lo, 0.0), np.where(ok, hi, 0.0)
            hist = hist * area[:, None, None].astype(hist.dtype)
            move = np.flatnonzero(lit & ((lo_r != lo[ray_px]) | (hi_r != hi[ray_px])))
            if move.size:
                h = hist[move]
                pr = ray_px[move]
                e = lo[pr, None] + (hi - lo)[pr, None] * np.linspace(0, 1, nd + 1)
                wr = np.maximum(hi_r[move] - lo_r[move], 1e-9 * (1.0 + np.abs(lo_r[move])))
                x = np.clip((e - lo_r[move, None]) / wr[:, None] * nd, 0.0, nd)
                i = np.minimum(x.astype(int), nd - 1)
                cum = np.concatenate([np.zeros(h.shape[:2] + (1,)), np.cumsum(h, -1)], -1)
                ii = np.broadcast_to(i[:, None, :], h.shape[:2] + (nd + 1,))
                c = np.take_along_axis(cum, ii, -1) + (x - i)[:, None, :] \
                    * np.take_along_axis(h, np.minimum(ii, nd - 1), -1)
                c[..., 0], c[..., -1] = 0.0, cum[..., -1]  # each ray's whole weight lands
                hist[move] = np.diff(c, axis=-1)
            return lo, hi, pix_sparse(hist)

        def add_layer(lay):
            layers.append(lay.cropped() if self.crop else lay)

        def volume_quantiles(delays, bins):
            """Delay quantiles of each column bin in ``bins`` from rays' histograms."""
            d_lo, d_hi, d_hist = pixel_delays(*delays)
            return {kb: quantiles_from_hist(d_lo, d_hi, d_hist[:, kb], self.delay_bins)
                    for kb in bins}

        def add_volume_layers(acc, base, tmpl, driver, delays=None):
            acc = pix(acc * area[:, None, None])  # (npix, nb, 5)
            lit = [kb for kb in range(nb) if acc[:, kb, 0].sum() > 0]
            # the delay distributions are converted when first read (sampling, transfer
            # functions, files): all bins of the volume at once, sharing the pixel sums
            shared_q = None if delays is None else \
                DeferredQuantiles(functools.partial(volume_quantiles, delays, lit), npix)
            for kb in range(nb):
                w = acc[:, kb, 0]
                if w.sum() <= 0:
                    continue
                sf = np.where(w > 0, w, 1.0)
                gm = np.where(w > 0, acc[:, kb, 1] / sf, 1.0)
                g2 = acc[:, kb, 2] / sf
                maps = {"NORM": w, "G": gm,
                        "SIGMA": np.where(w > 0, np.sqrt(np.clip(g2 - gm**2, 0, None)) / gm, 0.0),
                        "DELAY": acc[:, kb, 3] / sf,
                        "NH": self.nh_ism + nh_lo[kb] - np.log(np.clip(
                            np.where(w > 0, acc[:, kb, 4] / sf, 1.0), 1e-300, None)) / nh_sig[kb],
                        "NE": acc[:, kb, 5] / sf}
                dq = None if shared_q is None else \
                    shared_q.map(operator.itemgetter(kb), npix)
                add_layer(SpecMapLayer(f"{base}{kb}", scene.grid, [tmpl], maps,
                                       driver=driver, delay_quantiles=dq))

        def add_surface_layer(acc, mask, name, tmpls, tedges, driver, scale=None):
            """``scale``: a factor per template (applied by each pixel's template)."""
            w = pix(np.where(mask, acc[:, 0], 0.0) * area)
            if w.sum() <= 0:
                return
            q = [pix(np.where(mask, acc[:, k], 0.0) * area) for k in range(1, 7)]
            sf = np.where(w > 0, w, 1.0)
            gm = np.where(w > 0, q[0] / sf, 1.0)
            g2 = q[1] / sf
            mu = q[4] / sf
            tidx = np.clip(np.digitize(mu, tedges) - 1, 0, len(tmpls) - 1)
            maps = {"NORM": w if scale is None else w * np.asarray(scale)[tidx], "G": gm,
                    "SIGMA": np.where(w > 0, np.sqrt(np.clip(g2 - gm**2, 0, None)) / gm, 0.0),
                    "DELAY": q[2] / sf, "NH": self.nh_ism + q[3] / sf, "TIDX": tidx,
                    "NE": q[5] / sf}
            add_layer(SpecMapLayer(name, scene.grid, tmpls, maps, driver=driver))

        for iv, v in enumerate(vols):
            for ig, g in enumerate(groups):
                base = f"{self.name}_{v.name}"
                group = f"_{g['name']}" if multi else ""
                for ip, (suffix, tmpl, _, _) in enumerate(scat[iv][ig]):
                    if f"scat:{iv}:{ig}:{ip}" in res:
                        dly = f"dly:scat:{iv}:{ig}:{ip}"
                        delays = (res[dly], res[f"drng:scat:{iv}:{ig}"]) if dly in res else None
                        add_volume_layers(res[f"scat:{iv}:{ig}:{ip}"], base + suffix + group,
                                          tmpl, g["driver"], delays)
            if f"vemit:{iv}" in res:
                em = v.emission
                delays = (res[f"dly:vemit:{iv}"], res[f"drng:vemit:{iv}"]) \
                    if f"dly:vemit:{iv}" in res else None
                add_volume_layers(res[f"vemit:{iv}"], f"{self.name}_{v.name}_emit",
                                  build_spectrum(em["spectrum"], edges), em["driver"], delays)
        if bodies:
            which = res["which"]
            for ib, b in enumerate(bodies):
                for ig, g in enumerate(groups):
                    if b.reflection and f"refl:{ig}" in res:
                        tm, te = refl[ib][ig]
                        # an albedo per emission-angle bin given with the illuminator's
                        # reflect_as replaces the body's (neutral reflection only)
                        ra = g["spec"].get("reflect_as", {})
                        scale = (np.asarray(ra["albedo"], float) / b.albedo
                                 if b.reflection == "neutral" and b.albedo > 0
                                 and "albedo" in ra else None)
                        add_surface_layer(res[f"refl:{ig}"], which == ib,
                                          f"{self.name}_{b.name}"
                                          + (f"_{g['name']}" if multi else ""), tm, te,
                                          g["driver"], scale)
                if f"bemit:{ib}" in res:
                    em = b.emission
                    add_surface_layer(res[f"bemit:{ib}"], which == ib, f"{self.name}_{b.name}_emit",
                                      [build_spectrum(em["spectrum"], edges)], np.array([0.0, 1.0]),
                                      em["driver"])

        # ---- lamps: visibility and column along the line of sight
        info = {}
        n_np = np.asarray(f["n"])
        for lp in lamps:
            s_los = np.linspace(0.0, 2 * S, 20001)
            los = jnp.asarray(lp.pos[None, :] + s_los[:, None] * n_np)
            _, nabs_los, ne_los, excl, nabs_c_los, _, _ = gas(los)
            nabs_los = nabs_los + nabs_c_los  # a point's one sightline: the mean column
            blocked = bool(np.asarray(excl[1:]).any())
            col = float(np.trapezoid(np.asarray(nabs_los), s_los))
            col_e = float(np.trapezoid(np.asarray(ne_los), s_los))
            g_l = float(doppler(jnp.asarray(lp.vel), n))
            info[lp.name] = dict(column=col, electron_column=col_e, blocked=blocked, g=g_l)
            if not lp.visible or blocked:
                continue
            pos = np.asarray(lp.pos)
            sky = np.asarray((pos @ f["e_a"]) * u_a + (pos @ f["e_b"]) * u_b) / float(cm_per_uas)
            grid = RegularGrid(nx=1, ny=1, scale=1e-3, x0=self.x + float(sky[0]),
                               y0=self.y + float(sky[1]))
            sp = build_spectrum(lp.spectrum, edges)
            layers.append(SpecMapLayer(
                f"{self.name}_{lp.name}", grid, [sp],
                {"NORM": np.array([sp.photon_flux() * g_l**3]), "G": np.array([g_l]),
                 "NH": np.array([self.nh_ism + col]), "NE": np.array([col_e]),
                 "DELAY": np.array([-float(lp.pos @ n_np) / C_CM_S])}, driver=lp.driver))
        self._last = dict(lamps=info, cm_per_uas=float(cm_per_uas), extent_cm=float(S),
                          tau_es_max=tau_max, refined=refined,
                          groups=[dict(name=g["name"], nph=g["nph"], pos=g["pos"]) for g in groups])
        return layers


def _locate(grid, x, y):
    """Index of the pixel of ``grid`` containing each point (x, y) (uas), or -1."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if isinstance(grid, RegularGrid):
        ix = np.floor(grid.nx / 2 - (x - grid.x0) / grid.scale).astype(np.int64)
        iy = np.floor((y - grid.y0) / grid.scale + grid.ny / 2).astype(np.int64)
        ok = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
        return np.where(ok, iy * grid.nx + ix, -1)
    if isinstance(grid, QuadtreeGrid):
        out = np.full(x.shape, -1, np.int64)
        u = (x - (grid.x0 - grid.root_size / 2)) / grid.root_size  # 0..1 over the root
        v = (y - (grid.y0 - grid.root_size / 2)) / grid.root_size
        for lev in np.unique(decode_uniq(grid.uniq)[0]):
            ix, iy = np.floor(u * 2**lev).astype(np.int64), np.floor(v * 2**lev).astype(np.int64)
            ok = (ix >= 0) & (ix < 2**lev) & (iy >= 0) & (iy < 2**lev)
            q = encode_uniq(lev, np.where(ok, ix, 0), np.where(ok, iy, 0))
            k = np.minimum(np.searchsorted(grid.uniq, q), grid.n - 1)
            hit = ok & (grid.uniq[k] == q)
            out[hit] = k[hit]
        return out
    raise TypeError(f"no neighbour lookup for {type(grid).__name__}")


def _neighbours(grid):
    """(left, right) and (below, above) neighbours of every pixel, as two (n, 2) index
    arrays (-1 at the edge): the pixels just beyond the midpoints of its sides."""
    x, y = grid.centres()
    size = grid.sizes()
    h = 0.5 * size + 0.25 * size.min()
    return (np.stack([_locate(grid, x - h, y), _locate(grid, x + h, y)], 1),
            np.stack([_locate(grid, x, y - h), _locate(grid, x, y + h)], 1))


def _needs_refinement(res, grid, ss, tol, dg):
    """Pixels whose first-pass rays (ss x ss each, pixel by pixel) suggest that more rays
    would change them: for any emitter (each volume's scattering and emission, each body's
    surface), the brightness varies within the pixel, or bends between its neighbours, by
    more than ``tol`` of the pixel's (or, for faint pixels, the emitter's mean) brightness,
    or its Doppler factor changes by more than ``dg`` within the pixel or to a neighbour.
    Edges (limbs, occulting bodies, shadows) show up as such bends in what they bound."""
    n, k = grid.n, ss * ss
    flag = np.zeros(n, bool)
    axes = _neighbours(grid)
    which = res.get("which")
    emitters = []
    for key, acc in res.items():
        if key in ("tau_es", "which") or key.startswith(("dly:", "drng:")):
            continue
        a = acc.sum(axis=1) if acc.ndim == 3 else acc  # summed over column bins
        if acc.ndim == 2 and which is not None:  # a surface quantity: split by body
            emitters += [np.where((which == ib)[:, None], a, 0.0)
                         for ib in np.unique(which) if ib >= 0]
        else:
            emitters.append(a)
    for a in emitters:
        w, wg = a[:, 0].reshape(n, k), a[:, 1].reshape(n, k)  # per ray
        bright = w.mean(1)
        if not np.any(bright > 0):
            continue
        floor = bright[bright > 0].mean()
        scale = np.maximum(bright, floor)
        gp = np.where(bright > 0, wg.sum(1) / np.where(bright > 0, w.sum(1), 1.0), np.nan)
        if k > 1:
            flag |= np.abs(w - bright[:, None]).max(1) > tol * scale
            g = np.where(w > 0, wg / np.where(w > 0, w, 1.0), gp[:, None])
            flag |= np.nan_to_num(np.abs(g - gp[:, None]).max(1)) > dg
        lit = bright >= tol * floor
        for nbr in axes:
            lo, hi = nbr[:, 0], nbr[:, 1]
            both = (lo >= 0) & (hi >= 0)
            bend = np.abs(bright - 0.5 * (bright[np.maximum(lo, 0)] + bright[np.maximum(hi, 0)]))
            flag |= both & (bend > tol * scale)
            for q in (lo, hi):
                gq = gp[np.maximum(q, 0)]
                with np.errstate(invalid="ignore"):
                    flag |= (q >= 0) & lit & (np.abs(gp - gq) > dg)
    return flag


def _discretise(v, em, any_inside, rng, n_cand=20000, max_cand=2_560_000, min_hits=4000):
    """Point illuminators from an emitting volume: positions drawn ~ emissivity, each
    carrying an equal share of the volume's photon rate 4 pi integral(j dV), estimated by
    Monte Carlo over the bounding sphere (more candidates until ``min_hits`` land in the
    emitting region)."""
    c, R = np.asarray(v.bound["centre"]), float(v.bound["radius"])
    while True:
        u = rng.normal(size=(n_cand, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        pts = c + u * R * rng.random(n_cand)[:, None] ** (1 / 3)
        pj = jnp.asarray(pts)
        jc, jk = em["j"](pj)
        j = np.asarray(jnp.where(any_inside(pj), 0.0, jc + jk))
        hits = int(np.count_nonzero(j))
        if hits >= min_hits or n_cand >= max_cand:
            break
        n_cand *= 4
    if j.sum() <= 0:
        raise ValueError(f"{v.name}: no emission inside its bound to illuminate with")
    rel_err = j.std() / j.mean() / np.sqrt(n_cand)
    if rel_err > 0.02:
        warnings.warn(f"{v.name}: its photon rate as an illuminator is uncertain by "
                      f"{100 * rel_err:.0f}% (emission fills little of its bound)", stacklevel=3)
    total = 4 * np.pi * j.mean() * (4 / 3) * np.pi * R**3  # photons / s
    k = em["n_points"]
    cdf = np.cumsum(j) / j.sum()
    idx = np.searchsorted(cdf, (np.arange(k) + rng.random()) / k)
    return pts[np.minimum(idx, n_cand - 1)], np.full(k, total / k)
