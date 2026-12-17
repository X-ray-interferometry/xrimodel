from itertools import pairwise

import numpy as np
import pytest

import xrimodel as xm


def _one_pixel_specmap(**maps):
    grid = xm.RegularGrid(nx=1, ny=1, scale=1.0)
    e = xm.energy_grid(1.0, 12.0, 0.01)
    m = xm.Model(ra=0.0, dec=0.0)
    base = {"NORM": np.array([1.0])}
    base.update({k: np.array([v]) for k, v in maps.items()})
    m.add(xm.SpecMapLayer("pix", grid, [xm.gaussian_line(e, 4.0, 0.01)], base))
    return m


def test_point_source_counts_and_energies():
    e = xm.energy_grid(1.0, 10.0, 0.01)
    m = xm.Model(ra=0.0, dec=0.0)
    m.add(xm.SeparableLayer("pt", xm.powerlaw(e, 2.0, norm=1.0), x=5.0, y=-2.0))
    ph = xm.sample_photons(m, 0.0, 100.0, area=10.0, rng=0, sort=True)
    expected = 0.9 * 10 * 100  # photons/s/cm^2 * cm^2 * s
    assert abs(len(ph) - expected) < 5 * np.sqrt(expected)
    assert np.all(ph.x == 5.0) and np.all(ph.y == -2.0)
    # mean energy of E^-2 on [1, 10]: ln(10) / 0.9
    assert ph.energy.mean() == pytest.approx(np.log(10) / 0.9, rel=0.03)
    assert np.all(np.diff(ph.time) >= 0)


def test_specmap_energy_shift_and_broadening():
    m = _one_pixel_specmap(G=1.5, SIGMA=0.02)
    ph = xm.sample_photons(m, 0.0, 10000.0, area=1.0, rng=1)
    assert ph.energy.mean() == pytest.approx(6.0, abs=0.01)
    assert ph.energy.std() == pytest.approx(np.hypot(6.0 * 0.02, 1.5 * 0.01), rel=0.05)


@pytest.mark.parametrize("maps, tau", [
    ({"NH": 3e22}, 3e22 * 2.4e-22 * 4.0 ** (-8 / 3)),       # photoabsorption
    ({"NE": 1.5e24}, 1.5e24 * 6.6524587e-25 * 0.9848),      # Klein-Nishina, 0.985 sigma_T at 4 keV
])
def test_specmap_column_survival(maps, tau):
    m = _one_pixel_specmap(**maps)
    ph = xm.sample_photons(m, 0.0, 20000.0, area=1.0, rng=2)
    expected = 20000 * np.exp(-tau)
    assert abs(len(ph) - expected) < 5 * np.sqrt(expected)


def test_delay_shifts_driver():
    """A step driver switching on at t=100 reaches a pixel delayed by 50 s at t=150."""
    m = _one_pixel_specmap(DELAY=50.0)
    m.add_driver(xm.LightCurve([0.0, 99.999, 100.0, 1000.0], [0.0, 0.0, 2.0, 2.0], name="step"))
    m.layers[0].driver = "step"
    ph = xm.sample_photons(m, 0.0, 400.0, area=10.0, rng=3)
    assert ph.time.min() >= 150.0
    assert len(ph) > 0


def test_extended_layer_positions_follow_image():
    grid = xm.RegularGrid(nx=8, ny=8, scale=2.0)
    img = np.zeros(grid.n)
    img[5] = 1.0
    m = xm.Model(ra=0.0, dec=0.0)
    m.add(xm.SeparableLayer("one", xm.powerlaw(xm.energy_grid(), 2.0, 1.0), grid, img))
    ph = xm.sample_photons(m, 0.0, 10.0, area=1.0, rng=4)
    xc, yc = grid.centres()
    assert np.all(np.abs(ph.x - xc[5]) <= 1.0) and np.all(np.abs(ph.y - yc[5]) <= 1.0)


def test_psd_realisation_rms():
    f = np.linspace(1e-3, 0.5, 500)
    target_rms = 0.1
    psd = np.full(f.size, target_rms**2 / (f[-1] - f[0]))
    d = xm.PSDDriver(f, psd, seed=11, transform="linear").realise(0.0, 2e5)
    assert d.flux.mean() == pytest.approx(1.0, abs=0.01)
    assert d.flux.std() == pytest.approx(target_rms, rel=0.05)
    d2 = xm.PSDDriver(f, psd, seed=11, transform="linear").realise(0.0, 2e5)
    assert np.array_equal(d.flux, d2.flux)  # same seed, same light curve


def test_photon_layer_thinning_and_area_guard():
    m = xm.Model(ra=0.0, dec=0.0)
    n = 10000
    rng = np.random.default_rng(5)
    m.add(xm.PhotonLayer("p", np.sort(rng.random(n) * 100), np.zeros(n), np.zeros(n),
                         np.full(n, 3.0), area=100.0, tstart=0.0, tstop=100.0))
    ph = xm.sample_photons(m, 0.0, 50.0, area=25.0, rng=6)
    assert abs(len(ph) - n * 0.5 * 0.25) < 5 * np.sqrt(n * 0.125)
    with pytest.raises(ValueError):
        xm.sample_photons(m, 0.0, 50.0, area=200.0)


def test_shared_psd_driver_is_coherent_across_layers():
    """Regression: a delayed layer must follow the SAME realisation as its driver."""
    f = np.linspace(1e-3, 0.2, 200)
    psd = np.full(f.size, 0.3**2 / (f[-1] - f[0]))
    e = xm.energy_grid(1.0, 10.0, 0.1)
    m = xm.Model(ra=0.0, dec=0.0)
    m.add_driver(xm.PSDDriver(f, psd, name="drv", seed=3))
    m.add(xm.SeparableLayer("direct", xm.powerlaw(e, 2.0, 50.0), driver="drv"))
    grid = xm.RegularGrid(nx=1, ny=1, scale=1.0)
    m.add(xm.SpecMapLayer("echo", grid, [xm.gaussian_line(e, 6.4, 0.05)],
                          {"NORM": np.array([50.0]), "DELAY": np.array([20.0])}, driver="drv"))
    ph = xm.sample_photons(m, 0.0, 2000.0, area=10.0, rng=4)
    tb = np.arange(0.0, 2001.0, 2.0)
    a, _ = np.histogram(ph.time[ph.layer == 0], tb)
    b, _ = np.histogram(ph.time[ph.layer == 1], tb)
    a, b = a - a.mean(), b - b.mean()
    lags = np.arange(-20, 21)
    cc = [np.corrcoef(a[max(0, -k):a.size - max(0, k)], b[max(0, k):b.size - max(0, -k)])[0, 1]
          for k in lags]
    assert lags[int(np.argmax(cc))] * 2.0 == pytest.approx(20.0, abs=2.0)
    assert max(cc) > 0.8


def test_psd_span_gives_one_light_curve_for_any_window():
    f = np.linspace(1e-3, 0.1, 100)
    d = xm.PSDDriver(f, np.full(f.size, 0.01 / 0.099), seed=5, span=(0.0, 1000.0))
    t = np.linspace(300.0, 400.0, 50)
    assert np.allclose(d.prepare(0.0, 500.0)(t), d.prepare(250.0, 1000.0)(t))
    with pytest.raises(ValueError):
        d.prepare(900.0, 1100.0)


def _expected_counts(lc, a, b, n=200001):
    t = np.linspace(a, b, n)
    return np.trapezoid(lc(t), t)


def test_direct_sampling_follows_delayed_driver():
    """Counts per pixel and the arrival-time profile follow integral of D(t - delay)."""
    lc = xm.LightCurve([0.0, 100.0, 150.0, 300.0, 400.0], [0.2, 3.0, 0.0, 0.0, 1.5], name="lc")
    grid = xm.RegularGrid(nx=2, ny=1, scale=1.0)
    e = xm.energy_grid(1.0, 10.0, 0.1)
    m = xm.Model(ra=0.0, dec=0.0)
    m.add_driver(lc)
    m.add(xm.SpecMapLayer("two", grid, [xm.powerlaw(e, 2.0)],
                          {"NORM": np.array([30.0, 60.0]), "DELAY": np.array([0.0, 40.0])},
                          driver="lc"))
    ph = xm.sample_photons(m, 50.0, 350.0, area=10.0, rng=7)
    xc, _ = grid.centres()
    for p, (norm, d) in enumerate([(30.0, 0.0), (60.0, 40.0)]):
        sel = np.abs(ph.x - xc[p]) < 0.5
        exp_n = 10.0 * norm * _expected_counts(lc, 50.0 - d, 350.0 - d)
        assert abs(sel.sum() - exp_n) < 5 * np.sqrt(exp_n)
        tb = np.linspace(50.0, 350.0, 31)
        got, _ = np.histogram(ph.time[sel], tb)
        want = np.array([10.0 * norm * _expected_counts(lc, a - d, b - d, 2001)
                         for a, b in pairwise(tb)])
        assert np.all(np.abs(got - want) < 5 * np.sqrt(want) + 3)
    # the driver is zero on [150, 300]: no emission from the undelayed pixel there
    t0 = ph.time[np.abs(ph.x - xc[0]) < 0.5]
    assert not np.any((t0 > 150.0) & (t0 < 300.0))


@pytest.mark.parametrize("abs_model", ["powerlaw-approx", "edge-test"])
def test_direct_sampling_absorbed_spectrum(abs_model, monkeypatch):
    """The absorbed spectrum, band by band, including a cross-section with an edge (where
    transmission drops with energy), so the transmission bound must not undercut it."""
    from xrimodel.format import spectra

    def edge(e):
        e = np.asarray(e, float)
        return 2.4e-22 * e ** (-8 / 3) * np.where(e > 3.0, 4.0, 1.0)

    monkeypatch.setitem(spectra.ABS_MODELS, "edge-test", edge)
    e = xm.energy_grid(1.0, 8.0, 0.05)
    tmpl = xm.powerlaw(e, 1.5)
    grid = xm.RegularGrid(nx=1, ny=1, scale=1.0)
    m = xm.Model(ra=0.0, dec=0.0)
    nh, ne, g, flux, dur = 2e22, 5e23, 1.1, 200.0, 200.0
    m.add(xm.SpecMapLayer("abs", grid, [tmpl], {"NORM": np.array([flux]), "NH": np.array([nh]),
                                                "NE": np.array([ne]), "G": np.array([g])},
                          abs_model=abs_model))
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ph = xm.sample_photons(m, 0.0, dur, area=1.0, rng=8)
    sig = spectra.ABS_MODELS[abs_model]
    bands = np.linspace(1.1, 8.8, 15)
    eo = np.linspace(1.1, 8.8, 400001)  # observed energies
    dens = np.interp(eo / g, tmpl.centres, tmpl.normalised().values) / g \
        * np.exp(-nh * sig(eo) - ne * spectra.sigma_kn(eo))
    got, _ = np.histogram(ph.energy, bands)
    for (a, b), n in zip(pairwise(bands), got):
        s = (eo >= a) & (eo < b)
        want = flux * dur * np.trapezoid(dens[s], eo[s])
        assert abs(n - want) < 5 * np.sqrt(want) + 0.01 * want, (a, b, n, want)



@pytest.mark.parametrize("thinned", [False, True])
@pytest.mark.parametrize("window", [(0.0, 150.0), (31.0, 34.0)])
def test_delay_distribution_spreads_the_driver(thinned, window):
    """A pixel with half its light delayed by 10-20 s and half by 20-60 s sees the
    driver smeared by that distribution: arrival rate NORM * integral f(tau) D(t - tau)
    dtau, for windows longer and shorter than the delay segments."""
    t0, t1 = window
    pulse = ([0.0, 0.5, 2.0, 2.5, 200.0], [0.0, 40.0, 40.0, 0.0, 0.0])
    if thinned:  # a period derivative forces Lewis-Shedler thinning
        lc = xm.LightCurve(np.array(pulse[0]) / 200.0, pulse[1], name="d", periodic=True,
                           period=200.0, dperiod=(1e-12,))
        assert lc.table(0.0, 100.0) is None
    else:
        lc = xm.LightCurve(*pulse, name="d")
    grid = xm.RegularGrid(nx=1, ny=1, scale=1.0)
    e = xm.energy_grid(1.0, 10.0, 0.1)
    q = np.array([[10.0, 20.0, 60.0]])
    m = xm.Model(ra=0.0, dec=0.0)
    m.add_driver(lc)
    m.add(xm.SpecMapLayer("p", grid, [xm.powerlaw(e, 2.0)], {"NORM": np.array([5.0]),
                          "DELAY": np.array([27.5])}, driver="d", delay_quantiles=q))
    ph = xm.sample_photons(m, t0, t1, area=10.0, rng=11)
    tau = np.concatenate([np.linspace(10, 20, 2001), np.linspace(20, 60, 2001)])
    f = np.concatenate([np.full(2001, 0.5 / 10), np.full(2001, 0.5 / 40)])

    def rate(t):  # photons/s on 10 cm^2
        return 10.0 * 5.0 * np.array([np.trapezoid(f[:2001] * lc(x - tau[:2001]), tau[:2001])
                                      + np.trapezoid(f[2001:] * lc(x - tau[2001:]), tau[2001:])
                                      for x in np.atleast_1d(t)])

    tb = np.linspace(t0, t1, 16)
    want = np.array([np.trapezoid(rate(np.linspace(a, b, 41)), np.linspace(a, b, 41))
                     for a, b in pairwise(tb)])
    got, _ = np.histogram(ph.time, tb)
    assert abs(len(ph) - want.sum()) < 5 * np.sqrt(want.sum())
    assert np.all(np.abs(got - want) < 5 * np.sqrt(want) + 3)
    assert ph.time.min() >= t0 and ph.time.max() <= t1


def test_transfer_function_spreads_delay_quantiles():
    """Each of a pixel's equal-flux delay segments is spread evenly over its delays."""
    grid = xm.RegularGrid(nx=2, ny=1, scale=1.0)
    e = xm.energy_grid(1.0, 10.0, 0.1)
    q = np.array([[0.0, 4.0, 4.0, 8.0], [3.0, 3.0, 3.0, 3.0]])  # spread; a single delay
    lay = xm.SpecMapLayer("p", grid, [xm.powerlaw(e, 2.0)], {"NORM": np.array([3.0, 1.0])},
                          delay_quantiles=q)
    psi = xm.transfer_function(lay, np.array([1.0, 10.0]), np.arange(0.0, 9.0, 2.0))[0]
    # pixel 0: 1/3 on [0, 4], 1/3 at 4, 1/3 on [4, 8]; pixel 1: all at 3
    assert psi == pytest.approx([0.5, 0.5 + 1.0, 1.0 + 0.5, 0.5])

def test_periodic_driver_with_period_derivative_uses_thinning():
    lc = xm.LightCurve([0.0, 0.5], [0.5, 1.5], name="pul", periodic=True, period=7.0,
                       dperiod=(1e-4,))
    assert lc.table(0.0, 100.0) is None
    m = xm.Model(ra=0.0, dec=0.0)
    m.add_driver(lc)
    m.add(xm.SeparableLayer("p", xm.powerlaw(xm.energy_grid(), 2.0, 1.0), driver="pul"))
    ph = xm.sample_photons(m, 0.0, 1000.0, area=50.0, rng=9)
    want = m.layers[0].mean_photon_flux() * 50.0 * _expected_counts(lc, 0.0, 1000.0)
    assert abs(len(ph) - want) < 5 * np.sqrt(want)


def _rough_arf():
    """An awkward effective area: steps misaligned with spectral bins, a gap, a cliff."""
    rng = np.random.default_rng(0)
    edges = np.arange(0.5, 11.0, 0.037)
    v = 100.0 * rng.uniform(0.2, 1.0, edges.size - 1) * np.exp(-((edges[:-1] - 1.5) / 4.0) ** 2)
    v[(edges[:-1] > 4.0) & (edges[:-1] < 4.6)] = 0.0
    v[edges[:-1] > 9.0] *= 0.01
    return xm.EffectiveArea(edges, v)


def test_effective_area_lookup_and_range_max():
    arf = _rough_arf()
    lo, hi = arf.edges[:-1], arf.edges[1:]
    e = np.concatenate([arf.edges, np.random.default_rng(1).uniform(0.0, 12.0, 2000)])
    row = np.searchsorted(hi, e, side="right")  # XRISALIS' convention
    inside = (e >= lo[0]) & (row < hi.size)
    assert np.array_equal(arf(e), np.where(inside, arf.values[np.where(inside, row, 0)], 0.0))
    r = np.random.default_rng(2)
    a = r.uniform(0.0, 11.5, 3000)
    b = a + r.exponential(0.5, a.size)
    got = arf.range_max(a, b)
    for ai, bi, gi in zip(a, b, got):
        sel = (hi > ai) & (lo <= bi)
        assert gi == (arf.values[sel].max() if sel.any() else 0.0)
    gap = xm.EffectiveArea.from_bins([1.0, 2.0, 5.0], [2.0, 3.0, 6.0], [1.0, 2.0, 3.0])
    assert np.allclose(gap.edges, [1, 2, 3, 5, 6]) and np.allclose(gap.values, [1, 2, 0, 3])


def test_effective_area_matches_thinning_on_peak_area():
    """Sampling with an EffectiveArea equals sampling on its peak area and keeping each
    photon with probability A(E)/A_max, for every layer type and sampling path."""
    import warnings

    arf = _rough_arf()
    e = xm.energy_grid(0.4, 11.0, 0.05)
    m = xm.Model(ra=0.0, dec=0.0)
    m.add_driver(xm.LightCurve([0.0, 300.0, 600.0], [0.5, 2.0, 0.8], name="lc"))
    m.add_driver(xm.LightCurve([0.0, 0.5], [0.4, 1.6], name="pul", periodic=True,
                               period=37.0, dperiod=(1e-5,)))
    m.add(xm.SeparableLayer("point", xm.powerlaw(e, 1.8, 2.0), driver="lc"))
    grid = xm.RegularGrid(nx=3, ny=3, scale=1.0)
    img = np.arange(1.0, 10.0)
    m.add(xm.SeparableLayer("ext", xm.powerlaw(e, 2.5, 1.0), grid, img, driver="pul"))
    m.add(xm.SpecCubeLayer("cube", grid, e, np.outer(xm.powerlaw(e, 1.5, 0.1).values, img)))
    m.add(xm.SpecMapLayer("map", grid, [xm.powerlaw(e, 2.0), xm.gaussian_line(e, 6.4, 0.05)],
                          {"NORM": img / 3, "G": np.linspace(0.8, 1.3, 9),
                           "SIGMA": np.full(9, 0.01), "NH": np.geomspace(1e20, 5e22, 9),
                           "NE": np.full(9, 2e23), "DELAY": np.linspace(0.0, 80.0, 9),
                           "TIDX": np.arange(9) % 2}, driver="lc"))
    n = 60000
    r = np.random.default_rng(3)
    m.add(xm.PhotonLayer("phot", np.sort(r.uniform(0.0, 600.0, n)), np.zeros(n), np.zeros(n),
                         r.uniform(0.5, 11.0, n), area=500.0, tstart=0.0, tstop=600.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        direct = xm.sample_photons(m, 0.0, 600.0, area=arf, rng=4)
    ref = xm.sample_photons(m, 0.0, 600.0, area=arf.max, rng=5)
    ref = ref.select(np.random.default_rng(6).random(len(ref)) * arf.max < arf(ref.energy))
    bands = np.array([0.4, 1.0, 1.5, 2.0, 3.0, 4.0, 4.6, 6.0, 6.6, 8.0, 9.0, 12.0])
    for li, name in enumerate(direct.layer_names):
        a, _ = np.histogram(direct.energy[direct.layer == li], bands)
        b, _ = np.histogram(ref.energy[ref.layer == li], bands)
        assert a.sum() > 1000, name
        assert np.all(np.abs(a - b) < 5 * np.sqrt(a + b + 1)), (name, a, b)
        ta, _ = np.histogram(direct.time[direct.layer == li], np.linspace(0, 600, 7))
        tb, _ = np.histogram(ref.time[ref.layer == li], np.linspace(0, 600, 7))
        assert np.all(np.abs(ta - tb) < 5 * np.sqrt(ta + tb + 1)), (name, ta, tb)
    assert np.all(arf(direct.energy) > 0)  # nothing drawn where the area is zero


def test_sort_flag():
    m = xm.Model(ra=0.0, dec=0.0)
    e = xm.energy_grid(1.0, 10.0, 0.1)
    m.add(xm.SeparableLayer("a", xm.powerlaw(e, 2.0, 5.0)))
    m.add(xm.SeparableLayer("b", xm.powerlaw(e, 1.0, 5.0)))
    s = xm.sample_photons(m, 0.0, 100.0, area=10.0, rng=1, sort=True)
    u = xm.sample_photons(m, 0.0, 100.0, area=10.0, rng=1)  # default: unsorted
    assert np.all(np.diff(s.time) >= 0) and not np.all(np.diff(u.time) >= 0)
    order = np.argsort(u.time)
    assert np.array_equal(u.time[order], s.time) and np.array_equal(u.layer[order], s.layer)
