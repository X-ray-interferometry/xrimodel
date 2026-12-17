"""Draw photons (time, position, energy) from a :class:`~.layers.Model`.

Each layer is an inhomogeneous Poisson process. Pixel p of a layer has rate
``R_p * D(t - tau_p)``: its mean photon flux R_p times the collecting area, modulated
by the layer's driver D, delayed by the pixel's light-travel delay tau_p (0 unless a
SpecMap layer has a DELAY map), or averaged over the pixel's delay distribution when the
layer has ``delay_quantiles``.

Drivers that are piecewise linear (constant, tabulated and PSD light curves, periodic ones
without a period derivative) are sampled directly: pixel p receives a Poisson number of
photons with mean R_p * integral of D over [t0 - tau_p, t1 - tau_p], and each arrival time
inverts that integral exactly. SpecMap layers are split further into (pixel, template
bin) cells whose means include a bound on the transmission through the pixel's columns,
so only a small fraction of photons is then rejected by absorption (the exact
transmission at its energy over the bound). Other drivers fall back to Lewis-Shedler
thinning: candidates at the constant rate R_p * max(D), kept with probability
D(t - tau_p) / max(D). Both are exact and need no time x space cube. With a delay
distribution, the direct sampler picks one of the pixel's equal-flux delay segments
[a, b], an emission time s from D over [t0 - b, t1 - a], and keeps it with probability
L(s) / min(b - a, t1 - t0), L(s) the length of the delays in the segment that bring s
into [t0, t1] (at worst half are kept, when b - a = t1 - t0); its delay is then uniform
over those. Thinning draws each candidate's delay from the distribution.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ..units import UAS_PER_RAD
from .delays import delay_cdf, draw_delays
from .drivers import Constant
from .grid import offsets_to_radec
from .layers import Model, PhotonLayer, SeparableLayer, SpecCubeLayer, SpecMapLayer
from .spectra import cross_section, sigma_kn


@dataclass
class Photons:
    """Sampled photons: in no particular order unless sampled with ``sort=True`` (then by
    arrival time). Offsets in uas, energies in keV."""

    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    energy: np.ndarray
    layer: np.ndarray  # index into ``layer_names``
    layer_names: list[str]
    ra0: float
    dec0: float

    def __len__(self):
        return self.time.size

    def radec(self):
        """RA, Dec in degrees (see grid.offsets_to_radec for the precision caveat)."""
        return offsets_to_radec(self.x, self.y, self.ra0, self.dec0)

    def select(self, mask) -> Photons:
        return Photons(self.time[mask], self.x[mask], self.y[mask], self.energy[mask],
                       self.layer[mask], self.layer_names, self.ra0, self.dec0)

    def to_xrisalis_image(self, t0: float = 0.0):
        """Build an ``xrisalis.images.image`` (energies in J, loc in rad, integer toa).

        ``toa`` is ``floor(time - t0)``, i.e. an index into XRISALIS's 1-s pointing array,
        until XRISALIS accepts real times. ``loc`` follows the generator convention
        ``[x_east, y_north]`` in radians.
        """
        from xrisalis import images  # optional dependency

        im = images.image(len(self))
        im.energies = self.energy * 1.602176634e-16  # keV -> J
        im.loc = np.column_stack([self.x, self.y]) / UAS_PER_RAD
        im.toa = np.floor(self.time - t0).astype(int)
        return im


@dataclass
class EffectiveArea:
    """An energy-dependent collecting area (cm^2), constant on energy bins as in an ARF:
    ``values[i]`` on [``edges[i]``, ``edges[i+1]``) keV, zero outside.

    Pass one as ``area`` to :func:`sample_photons` to draw only the photons a detector
    with this area collects, instead of drawing on the peak area and discarding the rest.
    """

    edges: np.ndarray
    values: np.ndarray

    def __post_init__(self):
        self.edges = np.asarray(self.edges, float)
        self.values = np.asarray(self.values, float)
        if self.edges.ndim != 1 or self.values.shape != (self.edges.size - 1,):
            raise ValueError("EffectiveArea needs n+1 edges and n values")
        if np.any(np.diff(self.edges) <= 0):
            raise ValueError("EffectiveArea edges must be strictly ascending")
        if np.any(self.values < 0):
            raise ValueError("EffectiveArea values must be non-negative")
        # sparse table of range maxima: level j holds max(values[i : i + 2^j])
        levels = [self.values]
        while 2 ** len(levels) <= self.values.size:
            w = 2 ** (len(levels) - 1)
            prev = levels[-1]
            levels.append(np.maximum(prev[:-w], prev[w:]))
        self._levels = levels

    @classmethod
    def from_bins(cls, energ_lo, energ_hi, values):
        """From ARF-style bin bounds; gaps between bins get zero area."""
        lo, hi = np.asarray(energ_lo, float), np.asarray(energ_hi, float)
        v = np.asarray(values, float)
        if np.any(hi <= lo) or np.any(lo[1:] < hi[:-1] - 1e-12 * hi[:-1]):
            raise ValueError("bins must be ascending and must not overlap")
        gap = lo[1:] > hi[:-1] * (1 + 1e-12)
        edges = [lo[0]]
        vals = []
        for i in range(lo.size):
            if i and gap[i - 1]:
                edges.append(lo[i])
                vals.append(0.0)
            edges.append(hi[i])
            vals.append(v[i])
        return cls(np.array(edges), np.array(vals))

    @property
    def max(self) -> float:
        return float(self.values.max()) if self.values.size else 0.0

    def __call__(self, e) -> np.ndarray:
        e = np.asarray(e, float)
        i = np.searchsorted(self.edges, e, side="right") - 1
        ok = (i >= 0) & (i < self.values.size)
        return np.where(ok, self.values[np.clip(i, 0, self.values.size - 1)], 0.0)

    def range_max(self, a, b) -> np.ndarray:
        """Largest area on [a, b] (elementwise; zero where the range misses the bins)."""
        a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
        n = self.values.size
        ia = np.clip(np.searchsorted(self.edges, a, side="right") - 1, 0, n - 1)
        ib = np.clip(np.searchsorted(self.edges, b, side="right") - 1, 0, n - 1)
        ib = np.maximum(ib, ia)
        j = np.floor(np.log2(ib - ia + 1)).astype(int)
        out = np.zeros(a.shape)
        for lev in np.unique(j):
            sel = j == lev
            tab = self._levels[lev]
            out[sel] = np.maximum(tab[ia[sel]], tab[ib[sel] - 2 ** lev + 1])
        return np.where((b < self.edges[0]) | (a >= self.edges[-1]), 0.0, out)


class _ConstantArea:
    """A plain collecting area, with the interface of :class:`EffectiveArea`."""

    def __init__(self, value):
        self.value = float(value)
        self.max = self.value

    def __call__(self, e):
        return np.full(np.shape(e), self.value)

    def range_max(self, a, b):
        return np.full(np.broadcast(np.asarray(a), np.asarray(b)).shape, self.value)


def _as_area(area):
    return area if isinstance(area, EffectiveArea) else _ConstantArea(area)


def _keep_by_area(eff, e, bound, rng):
    """Mask keeping photons with probability A(E) / bound (all, for a constant area)."""
    if isinstance(eff, _ConstantArea):
        return np.ones(np.size(e), bool)
    return rng.random(np.size(e)) * bound < eff(e)


def _uniform_in_pixel(xc, yc, size, rng):
    return xc + (rng.random(xc.size) - 0.5) * size, yc + (rng.random(xc.size) - 0.5) * size


def _thin_times(n, t0, t1, driver, delay, dmax, rng):
    """Uniform candidate times on [t0, t1], kept with probability D(t - delay)/dmax."""
    t = t0 + (t1 - t0) * rng.random(n)
    if isinstance(driver, Constant):
        return t, np.ones(n, bool)
    keep = rng.random(n) * dmax < driver(t - delay)
    return t, keep


def sample_photons(model: Model, t0: float, t1: float, area: float, rng=None,
                   layers=None, sort: bool = False) -> Photons:
    """Sample photons arriving in [t0, t1] (s) on a collecting area (cm^2).

    ``area`` is a number or an :class:`EffectiveArea` (an energy-dependent area, e.g. a
    total ARF): with one, only the photons it collects are drawn. ``rng`` is a numpy
    Generator or a seed. ``layers`` optionally restricts sampling to
    the named layers. Detector and mirror responses are applied by the simulator.
    Photons come layer by layer, in no particular order within each; ``sort=True``
    orders them by arrival time, an O(n log n) sort that dominates the cost of large
    samples, so ask for it only when the order matters (histograms, light curves, images
    and the XRISALIS detector stage do not need it).
    """
    rng = np.random.default_rng(rng)
    area = _as_area(area)
    model.validate()
    out = {k: [] for k in ("time", "x", "y", "energy", "layer")}
    names = [lay.name for lay in model.layers]
    active = [lay for lay in model.layers if layers is None or lay.name in layers]
    prepared = _prepare_drivers(model, active, t0, t1)

    for li, lay in enumerate(model.layers):
        if lay not in active:
            continue
        if isinstance(lay, PhotonLayer):
            res = _sample_photon_layer(lay, t0, t1, area, rng)
        else:
            res = _sample_rate_layer(lay, prepared, t0, t1, area, rng)
        if res is None:
            continue
        for k, v in zip(("time", "x", "y", "energy"), res):
            out[k].append(v)
        out["layer"].append(np.full(res[0].size, li, dtype=np.int32))

    cat = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}
    if not sort:
        return Photons(cat["time"], cat["x"], cat["y"], cat["energy"],
                       cat["layer"].astype(np.int32), names, model.ra, model.dec)
    # unstable sort: arrival times are continuous, and it is ~1.6x faster on large lists
    order = np.argsort(cat["time"])
    return Photons(cat["time"][order], cat["x"][order], cat["y"][order], cat["energy"][order],
                   cat["layer"][order].astype(np.int32), names, model.ra, model.dec)


def _sample_photon_layer(lay: PhotonLayer, t0, t1, area, rng):
    if area.max > lay.area * (1 + 1e-12):
        raise ValueError(f"layer {lay.name!r} holds photons for {lay.area} cm^2; "
                         f"cannot sample a larger area ({area.max} cm^2)")
    sel = (lay.time >= t0) & (lay.time < t1) \
        & (rng.random(lay.time.size) * lay.area < area(lay.energy))
    return lay.time[sel], lay.x[sel], lay.y[sel], lay.energy[sel]


def _emission_window(lay, t0, t1):
    """Interval of emission times a layer needs for arrivals in [t0, t1]."""
    lo, hi = lay.delay_range() if isinstance(lay, SpecMapLayer) else (np.zeros(1),) * 2
    return t0 - max(float(hi.max()), 0.0), t1 - min(float(lo.min()), 0.0)


def _prepare_drivers(model, active, t0, t1):
    """Realise each driver ONCE over the union of its layers' windows.

    Layers sharing a driver must see the same realisation, or delayed (reprocessed)
    emission would not be coherent with its driver.
    """
    windows = {}
    for lay in active:
        name = getattr(lay, "driver", None)
        if name is None or isinstance(lay, PhotonLayer):
            continue
        a, b = _emission_window(lay, t0, t1)
        lo, hi = windows.get(name, (a, b))
        windows[name] = (min(lo, a), max(hi, b))
    return {name: model.drivers[name].prepare(lo - 1e-9, hi + 1e-9)
            for name, (lo, hi) in windows.items()}


def _sample_rate_layer(lay, prepared, t0, t1, area, rng):
    drv_name = getattr(lay, "driver", None)
    driver = prepared[drv_name] if drv_name else Constant()
    lo, hi = _emission_window(lay, t0, t1)
    table = driver.table(lo, hi)
    if table is not None:
        return _sample_direct(lay, _Cumulative(*table), t0, t1, area, rng)
    return _sample_thinned(lay, driver, t0, t1, area, rng)


def _sample_thinned(lay, driver, t0, t1, area, rng):
    dmax = driver.max_on(*_emission_window(lay, t0, t1))
    if dmax <= 0:
        return None

    rate = lay.mean_photon_flux() * area.max
    n = rng.poisson(rate * (t1 - t0) * dmax)
    if n == 0:
        return None
    # draw in chunks, so memory follows the photons that survive thinning, absorption
    # and the effective area rather than the candidates
    parts = []
    for k in range(0, n, _CHUNK):
        t, x, y, e = _draw(lay, driver, dmax, min(_CHUNK, n - k), t0, t1, rng)
        keep = _keep_by_area(area, e, area.max, rng)
        parts.append((t[keep], x[keep], y[keep], e[keep]))
    return _concat(parts)


_CHUNK = 2_000_000


def _draw(lay, driver, dmax, n, t0, t1, rng):
    """``n`` candidate photons of a rate layer, thinned by the driver (and absorbed)."""
    if isinstance(lay, SeparableLayer):
        t, keep = _thin_times(n, t0, t1, driver, 0.0, dmax, rng)
        t = t[keep]
        m = t.size
        if lay.grid is None:
            x, y = np.full(m, lay.x), np.full(m, lay.y)
        else:
            p = rng.choice(lay.grid.n, size=m, p=lay.image / lay.image.sum())
            xc, yc = lay.grid.centres()
            x, y = _uniform_in_pixel(xc[p], yc[p], lay.grid.sizes()[p], rng)
        return t, x, y, lay.spectrum.sample(m, rng)

    if isinstance(lay, SpecCubeLayer):
        bf = lay.bin_flux().ravel()
        flat = rng.choice(bf.size, size=n, p=bf / bf.sum())
        ebin, p = np.divmod(flat, lay.grid.n)
        t, keep = _thin_times(n, t0, t1, driver, 0.0, dmax, rng)
        ebin, p, t = ebin[keep], p[keep], t[keep]
        xc, yc = lay.grid.centres()
        x, y = _uniform_in_pixel(xc[p], yc[p], lay.grid.sizes()[p], rng)
        de = np.diff(lay.energy_edges)
        e = lay.energy_edges[ebin] + rng.random(ebin.size) * de[ebin]
        return t, x, y, e

    if isinstance(lay, SpecMapLayer):
        m_ = lay.maps
        norm = m_["NORM"]
        p = rng.choice(lay.grid.n, size=n, p=norm / norm.sum())
        q = lay.delay_quantiles
        delay = m_["DELAY"][p] if q is None else draw_delays(q[p], rng)
        t, keep = _thin_times(n, t0, t1, driver, delay, dmax, rng)
        p, t = p[keep], t[keep]
        # rest-frame energies per template
        e_rest = np.empty(p.size)
        tidx = m_["TIDX"][p].astype(int)
        for k, tmpl in enumerate(lay.templates):
            sel = tidx == k
            if sel.any():
                e_rest[sel] = tmpl.sample(int(sel.sum()), rng)
        e = m_["G"][p] * e_rest
        sig = m_["SIGMA"][p]
        if np.any(sig > 0):
            e = e * (1.0 + sig * rng.standard_normal(e.size))
            e = np.abs(e)
        nh, ne = m_["NH"][p], m_["NE"][p]
        survive = rng.random(e.size) < np.exp(-nh * cross_section(lay.abs_model)(e)
                                              - ne * sigma_kn(e))
        p, t, e = p[survive], t[survive], e[survive]
        xc, yc = lay.grid.centres()
        x, y = _uniform_in_pixel(xc[p], yc[p], lay.grid.sizes()[p], rng)
        return t, x, y, e

    raise TypeError(f"cannot sample layer of type {type(lay).__name__}")


# --------------------------------------------------------------------------- direct sampling


class _Cumulative:
    """Integral C(t) of a piecewise-linear driver (nodes t, values f), and its inverse."""

    def __init__(self, t, f):
        self.t, self.f = np.asarray(t, float), np.asarray(f, float)
        h = np.diff(self.t)
        self.slope = np.where(h > 0, np.diff(self.f) / np.where(h > 0, h, 1.0), 0.0)
        self.c = np.concatenate([[0.0], np.cumsum(0.5 * (self.f[1:] + self.f[:-1]) * h)])

    def at(self, x):
        x = np.clip(x, self.t[0], self.t[-1])
        i = np.clip(np.searchsorted(self.t, x, side="right") - 1, 0, self.t.size - 2)
        s = x - self.t[i]
        return self.c[i] + self.f[i] * s + 0.5 * self.slope[i] * s * s

    def inverse(self, u):
        """t with C(t) = u: on each segment, f s + a s^2 / 2 = r, solved stably."""
        u = np.clip(u, 0.0, self.c[-1])
        i = np.clip(np.searchsorted(self.c, u, side="right") - 1, 0, self.t.size - 2)
        r = u - self.c[i]
        fi = self.f[i]
        den = fi + np.sqrt(np.maximum(fi * fi + 2.0 * self.slope[i] * r, 0.0))
        s = np.where(den > 0, 2.0 * r / np.where(den > 0, den, 1.0), 0.0)
        return self.t[i] + np.clip(s, 0.0, self.t[i + 1] - self.t[i])


def _split_cells(counts, chunk):
    """Flat cell indices, one per photon, in pieces of about ``chunk`` photons."""
    cs = np.cumsum(counts)
    total = int(cs[-1]) if cs.size else 0
    cuts = np.searchsorted(cs, np.arange(chunk, total, chunk), side="left") + 1
    for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [counts.size]])):
        if b > a:
            yield np.repeat(np.arange(a, b), counts[a:b])


class _TransmissionBound:
    """Upper bound of exp(-NH sigma(E) - NE sigma_KN(E)) for observed energies up to b.

    The bound uses the smallest cross-section at any energy below b, from a fine table's
    running minimum (with a margin for its spacing), so it holds for cross-sections with
    edges, where transmission is not monotonic in energy.
    """

    def __init__(self, lay, active, n_sigma=8.0):
        m = lay.maps
        self.nh, self.ne = m["NH"][active], m["NE"][active]
        g, sig = m["G"][active], m["SIGMA"][active]
        self.scale = g * (1.0 + n_sigma * sig)  # beyond n_sigma, broadening is ignored
        self.sigma = cross_section(lay.abs_model)
        e_lo = min(t.edges[0] for t in lay.templates) * g.min() \
            * max(1.0 - n_sigma * sig.max(), 1e-3)
        e_hi = max(t.edges[-1] for t in lay.templates) * self.scale.max()
        step = 2e-4  # in ln E; the margin below covers sigma ~ E^-3 over one step
        n = int(np.ceil(np.log(e_hi / e_lo) / step)) + 2
        self.grid = np.geomspace(e_lo / 1.001, e_hi * 1.001, n)
        self.min_abs = np.minimum.accumulate(self.sigma(self.grid)) * (1.0 - 2e-3)

    def bound(self, pl, e_rest_hi):
        """(len(pl), len(e_rest_hi)) bounds for pixels ``pl`` and upper rest-frame edges."""
        b = self.scale[pl, None] * e_rest_hi[None, :]
        j = np.minimum(np.searchsorted(self.grid, b), self.grid.size - 1)
        return np.exp(-self.nh[pl, None] * self.min_abs[j] - self.ne[pl, None] * sigma_kn(b))

    def transmission(self, pix_local, e):
        return np.exp(-self.nh[pix_local] * self.sigma(e) - self.ne[pix_local] * sigma_kn(e))


def _times(cum, c_lo, dc, rng, delay=0.0):
    """Arrival times: emission times drawn from the driver over each window, plus delays."""
    return cum.inverse(c_lo + rng.random(np.size(dc)) * dc) + delay


def _sample_direct(lay, cum, t0, t1, area, rng):
    if isinstance(lay, SeparableLayer):
        c_lo = cum.at(t0)
        dc = cum.at(t1) - c_lo
        if dc <= 0:
            return None
        sp = lay.spectrum
        a_bin = area.range_max(sp.edges[:-1], sp.edges[1:])  # per spectrum bin
        counts = rng.poisson(sp.values * sp.widths * a_bin * dc)
        parts = []
        for kb in _split_cells(counts, _CHUNK):
            m = kb.size
            t = _times(cum, c_lo, np.full(m, dc), rng)
            e = sp.edges[kb] + rng.random(m) * sp.widths[kb]
            keep = _keep_by_area(area, e, a_bin[kb], rng)
            t, e, m = t[keep], e[keep], int(keep.sum())
            if lay.grid is None:
                x, y = np.full(m, lay.x), np.full(m, lay.y)
            else:
                p = rng.choice(lay.grid.n, size=m, p=lay.image / lay.image.sum())
                xc, yc = lay.grid.centres()
                x, y = _uniform_in_pixel(xc[p], yc[p], lay.grid.sizes()[p], rng)
            parts.append((t, x, y, e))
        return _concat(parts) if parts else None

    if isinstance(lay, SpecCubeLayer):
        c_lo = cum.at(t0)
        dc = cum.at(t1) - c_lo
        if dc <= 0:
            return None
        a_bin = area.range_max(lay.energy_edges[:-1], lay.energy_edges[1:])
        counts = rng.poisson((lay.bin_flux() * a_bin[:, None]).ravel() * dc)
        xc, yc = lay.grid.centres()
        size = lay.grid.sizes()
        de = np.diff(lay.energy_edges)
        parts = []
        for cells in _split_cells(counts, _CHUNK):
            ebin, p = np.divmod(cells, lay.grid.n)
            e = lay.energy_edges[ebin] + rng.random(cells.size) * de[ebin]
            keep = _keep_by_area(area, e, a_bin[ebin], rng)
            ebin, p, e = ebin[keep], p[keep], e[keep]
            t = _times(cum, c_lo, np.full(e.size, dc), rng)
            x, y = _uniform_in_pixel(xc[p], yc[p], size[p], rng)
            parts.append((t, x, y, e))
        return _concat(parts) if parts else None

    if isinstance(lay, SpecMapLayer):
        return _sample_specmap_direct(lay, cum, t0, t1, area, rng)

    raise TypeError(f"cannot sample layer of type {type(lay).__name__}")


_CELL_BLOCK = 4_000_000  # (pixel, energy bin) cells per block


class _DelayedTimes:
    """Arrival times in [t0, t1] for photons of the active pixels of a SpecMap layer, and
    the driver integral (or its bound) that sets each pixel's photon count."""

    def __init__(self, lay, active, cum, t0, t1):
        self.cum, self.t0, self.t1 = cum, t0, t1
        q = lay.delay_quantiles
        if q is None:
            self.tau = lay.maps["DELAY"][active]
            self.c_lo = cum.at(t0 - self.tau)
            self.dc = cum.at(t1 - self.tau) - self.c_lo  # driver over each pixel's window
            self.segments = False
            return
        q = q[active]
        self.a, self.b = q[:, :-1], q[:, 1:]  # equal-flux delay segments
        width = self.b - self.a
        self.s_lo = cum.at(t0 - self.b)
        self.s_dc = cum.at(t1 - self.a) - self.s_lo  # driver over each segment's window
        self.lmax = np.minimum(width, t1 - t0)
        jw = np.where(width > 0, self.lmax / np.where(width > 0, width, 1.0), 1.0) * self.s_dc
        self.seg_cum = np.cumsum(jw, axis=1)
        self.dc = self.seg_cum[:, -1] / self.a.shape[1]  # mean over the K segments
        self.segments = True

    def draw(self, pl, rng):
        """Arrival times for photons of active pixels ``pl``, and which to keep (None:
        all)."""
        if not self.segments:
            return _times(self.cum, self.c_lo[pl], self.dc[pl], rng, self.tau[pl]), None
        m, k = pl.size, self.a.shape[1]
        u = rng.random(m) * self.seg_cum[pl, -1]
        j = np.zeros(m, int)
        for i in range(k - 1):
            j += self.seg_cum[pl, i] < u
        a, b = self.a[pl, j], self.b[pl, j]
        s = self.cum.inverse(self.s_lo[pl, j] + rng.random(m) * self.s_dc[pl, j])
        lo = np.maximum(a, self.t0 - s)
        span = np.clip(np.minimum(b, self.t1 - s) - lo, 0.0, None)
        point = b <= a
        keep = point | (rng.random(m) * self.lmax[pl, j] < span)
        return s + np.where(point, a, lo + rng.random(m) * span), keep


def _sample_specmap_direct(lay, cum, t0, t1, area, rng):
    m = lay.maps
    active = np.flatnonzero(m["NORM"] > 0)
    if active.size == 0:
        return None
    times = _DelayedTimes(lay, active, cum, t0, t1)
    rate = m["NORM"][active] * times.dc  # per unit area
    absorbed = bool(np.any(m["NH"][active] > 0) or np.any(m["NE"][active] > 0))
    env = _TransmissionBound(lay, active) if absorbed else None
    tidx = m["TIDX"][active].astype(int)
    xc, yc = lay.grid.centres()
    size = lay.grid.sizes()
    g, sig = m["G"], m["SIGMA"]
    reach_lo = g[active] * np.maximum(1.0 - 8.0 * sig[active], 0.0)  # energy reach of
    reach_hi = g[active] * (1.0 + 8.0 * sig[active])                 # rest-frame 1 keV
    parts, over = [], 0
    for k, tmpl in enumerate(lay.templates):
        prob = tmpl.values * tmpl.widths
        prob = prob / prob.sum()
        bins = np.flatnonzero(prob > 0)
        pk = np.flatnonzero((tidx == k) & (rate > 0))
        step = max(1, _CELL_BLOCK // max(bins.size, 1))
        for b0 in range(0, pk.size, step):
            blk = pk[b0:b0 + step]  # indices into ``active``
            lam = rate[blk, None] * prob[None, bins]
            bnd = env.bound(blk, tmpl.edges[bins + 1]) if env else None
            if bnd is not None:
                lam = lam * bnd
            a_bnd = area.range_max(reach_lo[blk, None] * tmpl.edges[None, bins],
                                   reach_hi[blk, None] * tmpl.edges[None, bins + 1])
            lam = lam * a_bnd
            counts = rng.poisson(lam).ravel()
            for cells in _split_cells(counts, _CHUNK):
                bi, ki = np.divmod(cells, bins.size)
                pl = blk[bi]
                t, kept = times.draw(pl, rng)
                if kept is not None:
                    bi, ki, pl, t = bi[kept], ki[kept], pl[kept], t[kept]
                pix = active[pl]
                kb = bins[ki]
                e = (tmpl.edges[kb] + rng.random(kb.size) * tmpl.widths[kb]) * g[pix]
                s = sig[pix]
                if np.any(s > 0):
                    e = np.abs(e * (1.0 + s * rng.standard_normal(e.size)))
                ratio = np.ones(e.size)
                if env is not None:
                    ratio = env.transmission(pl, e) / bnd[bi, ki]
                if not isinstance(area, _ConstantArea):
                    ratio = ratio * area(e) / a_bnd[bi, ki]
                if env is not None or not isinstance(area, _ConstantArea):
                    over += int(np.count_nonzero(ratio > 1.0 + 1e-9))
                    keep = rng.random(e.size) < ratio
                    pix, t, e = pix[keep], t[keep], e[keep]
                x, y = _uniform_in_pixel(xc[pix], yc[pix], size[pix], rng)
                parts.append((t, x, y, e))
    if over:
        warnings.warn(f"{lay.name}: {over} photons exceeded their transmission or "
                      "effective-area bound (broadening beyond 8 sigma); they were kept "
                      "slightly too often", stacklevel=3)
    return _concat(parts) if parts else None


def _concat(parts):
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def transfer_function(layer: SpecMapLayer, energy_edges, delay_edges, chunk=4096):
    """Energy-delay transfer function psi(E, tau) of a SpecMap layer.

    Returns an array (n_energy_bins, n_delay_bins) of photons/s/cm^2: the mean photon
    flux arriving in each energy bin with each delay. Convolving the driver light curve
    with psi along tau gives the layer's light curve in each energy band; this is the
    impulse response that spectral-timing codes such as nDspec turn into lags and cross
    spectra. A pixel's flux is spread over its delay distribution (``delay_quantiles``)
    or put at its DELAY. Broadening (SIGMA) is ignored, as in ``specmap_projection``.
    """
    energy_edges = np.asarray(energy_edges, float)
    delay_edges = np.asarray(delay_edges, float)
    m = layer.maps
    ec = 0.5 * (energy_edges[1:] + energy_edges[:-1])
    sigma = cross_section(layer.abs_model)(ec)
    s_es = sigma_kn(ec)
    q = layer.delay_quantiles
    if q is None:  # one delay per pixel: a zero-width segment
        q = np.repeat(m["DELAY"][:, None], 2, axis=1)
    lo, hi = layer.delay_range()
    inside = (m["NORM"] > 0) & (hi >= delay_edges[0]) & (lo < delay_edges[-1])
    psi = np.zeros((energy_edges.size - 1, delay_edges.size - 1))
    tidx = m["TIDX"].astype(int)
    for k, tmpl in enumerate(layer.templates):
        sel = np.flatnonzero((tidx == k) & inside)
        for s in range(0, sel.size, chunk):
            idx = sel[s:s + chunk]
            cdf = tmpl.cdf_at(energy_edges[None, :] / m["G"][idx, None])
            binf = np.diff(cdf, axis=1) * m["NORM"][idx, None]
            binf *= np.exp(-m["NH"][idx, None] * sigma[None, :] - m["NE"][idx, None] * s_es[None, :])
            psi += binf.T @ np.diff(delay_cdf(q[idx], delay_edges), axis=1)
    return psi
