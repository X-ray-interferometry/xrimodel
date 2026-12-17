"""Per-pixel delay distributions of SpecMap layers.

A pixel's light reaches the observer with a spread of delays: the near and far sides of
the gas on its line of sight, and the spread over the pixel. A SpecMap layer can carry
that distribution as ``delay_quantiles``, an array (npix, K+1): the delays below which
0, 1/K, ..., 1 of the pixel's flux arrives, with the flux spread evenly in delay between
neighbouring quantiles (K equal-flux segments). Without it a pixel has the single delay
``DELAY``.
"""

from __future__ import annotations

import numpy as np


def quantiles_from_hist(lo, hi, hist, k):
    """Quantiles (n, k+1) of n histograms ``hist`` (n, m) on m equal bins over [lo, hi]
    (flux spread evenly within each bin). Rows without flux get lo."""
    hist = np.clip(np.asarray(hist, float), 0.0, None)
    m = hist.shape[1]
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    q = np.repeat(lo[:, None], k + 1, axis=1)
    tot = hist.sum(1)
    rows = np.flatnonzero(tot > 0)
    if rows.size == 0:
        return q
    h = hist[rows] / tot[rows, None]
    c = np.concatenate([np.zeros((rows.size, 1)), np.cumsum(h, 1)], 1)  # (r, m+1), 0..1
    frac = np.linspace(0.0, 1.0, k + 1)
    # one search over all rows: row i's CDF shifted by 2 i keeps the rows apart
    off = 2.0 * np.arange(rows.size)[:, None]
    pos = np.searchsorted((c + off).ravel(), (frac[None, :] + off).ravel() - 1e-12)
    j = np.clip(pos.reshape(rows.size, k + 1) - (m + 1) * np.arange(rows.size)[:, None] - 1,
                0, m - 1)  # c[j] < frac <= c[j + 1]
    hj = np.take_along_axis(h, j, 1)
    cj = np.take_along_axis(c, j, 1)
    x = j + np.where(hj > 0, (frac[None, :] - cj) / np.where(hj > 0, hj, 1.0), 0.0)
    x[:, 0] = np.argmax(h > 0, 1)  # the outer edges of the occupied bins
    x[:, -1] = m - np.argmax(h[:, ::-1] > 0, 1)
    x = np.maximum.accumulate(np.clip(x, 0.0, m), axis=1)
    q[rows] = lo[rows, None] + (hi - lo)[rows, None] * x / m
    return q


class DeferredQuantiles:
    """``delay_quantiles`` (n, K+1) computed when first needed: ``make()`` returns them.

    A render makes these, so that one whose delays nothing reads (images, spectra) never
    converts its delay histograms. The value is computed once; ``take`` and ``map`` make
    deferred rows of it or arrays derived from it. Copies and pickles carry the value, not
    ``make``: a deep copy is deferred too, with its own array."""

    def __init__(self, make, n):
        self._make, self.n, self._value = make, int(n), None

    def __call__(self) -> np.ndarray:
        if self._make is not None:
            self._value = self._make()
            self._make = None  # let go of what it was made from
        return self._value

    def map(self, fn, n):
        """Deferred ``fn(value)``, of n rows."""
        return DeferredQuantiles(lambda: fn(self()), n)

    def take(self, idx):
        """Deferred rows ``idx``."""
        idx = np.asarray(idx)
        return self.map(lambda q: q[idx], idx.size)

    def __deepcopy__(self, memo):
        return self.map(np.copy, self.n)

    def __getstate__(self):
        return {"_make": None, "n": self.n, "_value": self()}


def draw_delays(q, rng):
    """One delay per row of quantiles ``q`` (m, K+1): a segment at random, then a uniform
    delay within it."""
    q = np.asarray(q, float)
    k = q.shape[1] - 1
    j = rng.integers(0, k, q.shape[0])
    rows = np.arange(q.shape[0])
    a = q[rows, j]
    return a + rng.random(q.shape[0]) * (q[rows, j + 1] - a)


def delay_cdf(q, edges):
    """Fraction of each pixel's flux (rows of ``q``) arriving before each delay in
    ``edges``: (n, len(edges)). A zero-width segment counts from just after its delay, so
    a single delay falls in the bin [e_i, e_i+1) that holds it, as with np.digitize."""
    q = np.asarray(q, float)
    e = np.asarray(edges, float)[None, :, None]
    a, b = q[:, None, :-1], q[:, None, 1:]
    w = b - a
    inside = np.clip((e - a) / np.where(w > 0, w, 1.0), 0.0, 1.0)
    return np.where(w > 0, inside, (e > a).astype(float)).mean(-1)
