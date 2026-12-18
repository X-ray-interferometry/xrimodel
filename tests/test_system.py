"""System3D against closed-form results."""

import numpy as np
import pytest

pytest.importorskip("jax")

import jax.numpy as jnp

import xrimodel as xm
from xrimodel.engine import (
    BetaWind,
    BiCone,
    CustomVolume,
    GasTorus,
    Jet,
    Lamp,
    Loop,
    Scene,
    Shell,
    Sphere,
    System3D,
    ThinDisc,
    build_spectrum,
)
from xrimodel.engine.primitives import RSUN_CM, clump_factor
from xrimodel.engine.system import NE_PER_H, SIGMA_T
from xrimodel.units import C_CM_S, PC_CM, UAS_PER_RAD

D_PC = 100.0
UAS_PER_RSUN = RSUN_CM / (D_PC * PC_CM) * UAS_PER_RAD  # ~46.5
LAMP = {"kind": "powerlaw", "gamma": 2.0, "norm": 1.0}


def _render(system, grid, distance_pc=D_PC):
    sc = Scene(ra=0.0, dec=0.0, distance_pc=distance_pc, grid=grid)
    sc.add(system)
    return sc.render()


def _flux(model, prefix):
    return sum(L.mean_photon_flux() for L in model.layers if L.name.startswith(prefix))


def _centre_grid(half_uas, level=9):
    return xm.QuadtreeGrid.refine(2 * half_uas, lambda x, y, s: np.hypot(x, y) < 4 * s + 0.5,
                                  max_level=level, min_level=5)


@pytest.mark.parametrize("extended", [False, True])
def test_thin_sphere_scatters_tau_of_the_light(extended):
    """A lamp (or a small emitting ball) at the centre of a uniform, optically thin
    sphere: the scattered fraction is tau = n_e sigma_T (R - r_in)."""
    n0, r_in = 1.5e11, 0.01
    tau = NE_PER_H * n0 * SIGMA_T * (1.0 - r_in) * RSUN_CM
    gas = Shell(name="gas", r_in=r_in, r_out=1.0, n0=n0, absorption="none")
    if extended:
        a, j0 = 1e-3, 1e3
        src = Shell(name="src", r_out=a, n0=1.0, scatter=0.0, absorption="none",
                    emission={"spectrum": LAMP, "j0": j0, "illuminates": True, "n_points": 8})
        system = System3D(name="s", length_unit="Rsun", volumes=[gas, src], extent=1.05)
        n_emit = 4 * np.pi * j0 * (4 / 3) * np.pi * (a * RSUN_CM) ** 3
        ref = n_emit / (4 * np.pi * (D_PC * PC_CM) ** 2)
    else:
        system = System3D(name="s", length_unit="Rsun", lamps=[Lamp(name="lamp", spectrum=LAMP)],
                          volumes=[gas], extent=1.05)
        ref = build_spectrum(LAMP, xm.energy_grid()).photon_flux()
    m = _render(system, _centre_grid(1.1 * UAS_PER_RSUN))
    assert _flux(m, "s_gas") / ref == pytest.approx(tau, rel=0.03)




def test_thin_sphere_delay_distribution():
    """The delays of a lamp's light scattered by a uniform thin sphere: gas at radius r
    and angle theta from the line of sight is delayed by r (1 - cos theta) / c, with
    weight dr / r times the Thomson law, so f(t) ~ integral over r > max(r_in, ct/2) of
    3/4 (1 + (1 - ct/r)^2) dr / r. Each pixel carries its own distribution: the near and
    far sides of the sphere share a pixel, so a mean delay per pixel misplaces ~40%."""
    n0, r_in = 1.5e11, 0.01
    rc = RSUN_CM / C_CM_S
    r = np.geomspace(r_in, 1.0, 4001)[None, :]
    tt = np.linspace(0.0, 2.0, 2001)[:, None]
    f = np.trapezoid(np.where(r >= np.maximum(r_in, tt / 2), 0.75 * (1 + (1 - tt / r) ** 2) / r,
                              0.0), r, axis=1)
    tt = tt[:, 0]
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(tt))])
    edges = np.linspace(0.0, 2.0, 21)
    want = np.diff(np.interp(edges, tt, cum))
    want /= want.sum()
    grid = xm.RegularGrid(nx=32, ny=32, scale=2.2 * UAS_PER_RSUN / 32)
    for bins, lo, hi in [(16, 0.0, 0.025), (0, 0.3, 0.5)]:
        gas = Shell(name="gas", r_in=r_in, r_out=1.0, n0=n0, absorption="none")
        system = System3D(name="s", length_unit="Rsun", lamps=[Lamp(name="lamp", spectrum=LAMP)],
                          volumes=[gas], extent=1.05, delay_bins=bins)
        m = _render(system, grid)
        lay = [L for L in m.layers if L.name.startswith("s_gas")]
        assert all((L.delay_quantiles is None) == (bins == 0) for L in lay)
        psi = sum(xm.transfer_function(L, np.array([2.0, 3.0]), edges * rc)[0] for L in lay)
        misplaced = 0.5 * np.abs(psi / psi.sum() - want).sum()
        assert lo <= misplaced < hi

@pytest.mark.parametrize("inclination", [0.0, 70.0])
def test_bicone_scatters_with_the_thomson_phase_function(inclination):
    """A lamp at the apex of a uniform, optically thin bicone (half-angle 35 deg): the
    scattered continuum is F tau (1/4pi) integral over the cones of 3/4 (1 + cos^2 theta),
    theta between the radial direction and the line of sight, so 1.31 times the isotropic
    value face-on and less towards edge-on; the fluorescent line is isotropic,
    F tau yield Omega / 4pi, and gets its own layers."""
    n0, r_in, r_out, half, yld = 1e11, 0.05, 1.0, 35.0, 0.3
    tau = NE_PER_H * n0 * SIGMA_T * (r_out - r_in) * RSUN_CM
    c, i = np.cos(np.deg2rad(half)), np.deg2rad(inclination)
    omega = 4 * np.pi * (1 - c)  # both cones
    # integral over the cones of (r.n)^2, averaged over azimuth: mu^2 cos^2 i + (1 - mu^2) sin^2 i / 2
    mu2 = 4 * np.pi * ((1 - c**3) / 3 * np.cos(i) ** 2
                       + ((1 - c) - (1 - c**3) / 3) * np.sin(i) ** 2 / 2)
    cont = tau * 0.75 * (omega + mu2) / (4 * np.pi)
    line = tau * yld * omega / (4 * np.pi)
    cone = BiCone(name="cone", r_in=r_in, r_out=r_out, half_angle=half, n0=n0, index=0.0,
                  lines=[{"e0": 6.4, "sigma": 0.01, "yield": yld}])
    system = System3D(name="s", length_unit="Rsun", inclination=inclination,
                      lamps=[Lamp(name="lamp", spectrum=LAMP)], volumes=[cone], extent=1.05)
    m = _render(system, xm.RegularGrid(nx=64, ny=64, scale=2.2 * UAS_PER_RSUN / 64))
    ref = build_spectrum(LAMP, xm.energy_grid()).photon_flux()
    f_line = _flux(m, "s_cone_lines")
    f_cont = _flux(m, "s_cone") - f_line
    assert f_cont / ref == pytest.approx(cont, rel=0.02)
    assert f_line / ref == pytest.approx(line, rel=0.02)
    assert abs(cont / (tau * omega / (4 * np.pi)) - 1) > 0.1  # not the isotropic answer

def test_incident_column_is_added_to_the_scattered_light():
    """Lamp inside a neutral absorbing shell (0.2-0.3 R), scattering shell outside
    (0.5-1 R): rays passing outside the absorber (impact parameter 0.32-0.48 R) see only
    the column between lamp and scatterer, n1 (0.3 - 0.2) R."""
    n1 = 3e22 / (0.1 * RSUN_CM)
    system = System3D(
        name="s", length_unit="Rsun", lamps=[Lamp(name="lamp", spectrum=LAMP)],
        volumes=[Shell(name="abs", r_in=0.2, r_out=0.3, n0=n1, scatter=0.0),
                 Shell(name="sc", r_in=0.5, r_out=1.0, n0=1e9, absorption="none")],
        extent=1.05, column_grid=(48, 96, 256))
    grid = xm.RegularGrid(nx=48, ny=48, scale=2.2 * UAS_PER_RSUN / 48)
    m = _render(system, grid)
    layers = [L.on_grid(grid) for L in m.layers if L.name.startswith("s_sc")]  # cropped
    x, y = grid.centres()
    b = np.hypot(x, y) / UAS_PER_RSUN
    w = sum(L.maps["NORM"] for L in layers)
    wnh = sum(L.maps["NORM"] * L.maps["NH"] for L in layers)
    sel = (b > 0.32) & (b < 0.48)
    assert wnh[sel].sum() / w[sel].sum() == pytest.approx(3e22, rel=0.03)


def test_column_bins_keep_the_soft_x_ray_transmission():
    """Lamp inside a neutral absorbing shell (0.2-0.3 R), scattering shell outside: in
    front of the lamp the scattered light has passed the absorber once (3e22), behind it
    up to three times (9e22), so the columns of a pixel near the centre span a factor of
    three: at 1.5-3 keV one to four absorption depths. Against 61 narrow bins, absorbing
    each default bin by its mean column made that light 12-33% too faint; with each bin's
    transmission it is within 5% above 2 keV and 15% at 1.5-2 keV, where the two ends of
    the spread differ by four depths."""
    n1 = 3e22 / (0.1 * RSUN_CM)
    fine = (0.0, *np.geomspace(1e19, 1e25, 60))
    flux = []
    for bins in (System3D.nh_bins, fine):
        system = System3D(
            name="s", length_unit="Rsun", lamps=[Lamp(name="lamp", spectrum=LAMP)],
            volumes=[Shell(name="abs", r_in=0.2, r_out=0.3, n0=n1, scatter=0.0),
                     Shell(name="sc", r_in=0.5, r_out=1.0, n0=1e9, absorption="none")],
            extent=1.05, nh_bins=bins, delay_bins=0)
        grid = xm.RegularGrid(nx=32, ny=32, scale=2.2 * UAS_PER_RSUN / 32)
        m = _render(system, grid)
        layers = [L.on_grid(grid) for L in m.layers if L.name.startswith("s_sc")]
        x, y = grid.centres()
        inner = np.hypot(x, y) < 0.18 * UAS_PER_RSUN  # sight lines through the absorber
        flux.append([sum(xm.specmap_projection(L, edges=np.linspace(lo, hi, 21))[1][inner].sum()
                         for L in layers) for lo, hi in ((1.5, 2.0), (2.0, 3.0), (3.0, 6.0))])
    np.testing.assert_allclose(flux[0][1:], flux[1][1:], rtol=0.05)
    assert flux[0][0] == pytest.approx(flux[1][0], rel=0.15)


def test_cropped_layers_hold_the_same_light():
    """Layers are cropped to where they have light; put back on the scene grid they
    equal the uncropped render exactly, delay distributions included."""
    grid = xm.RegularGrid(nx=40, ny=40, scale=4.0 * UAS_PER_RSUN / 40)
    out = []
    for crop in (True, False):
        system = System3D(
            name="s", length_unit="Rsun", lamps=[Lamp(name="lamp", spectrum=LAMP)],
            volumes=[Shell(name="abs", r_in=0.2, r_out=0.3, n0=3e22 / (0.1 * RSUN_CM), scatter=0.0),
                     Shell(name="sc", r_in=0.5, r_out=1.0, n0=1e9, absorption="none")],
            extent=1.05, delay_bins=4, crop=crop)
        out.append(_render(system, grid))
    cropped, full = out
    assert [L.name for L in cropped.layers] == [L.name for L in full.layers]
    ext = [(a, b) for a, b in zip(cropped.layers, full.layers) if b.grid.n > 1]
    assert ext and all(a.grid.n < 0.6 * grid.n for a, _ in ext)
    for a, b in ext:
        back = a.on_grid(grid)
        assert np.array_equal(back.maps["NORM"], b.maps["NORM"]), a.name
        lit = b.maps["NORM"] > 0  # dark pixels' other maps mean nothing
        for k in ("G", "SIGMA", "DELAY", "NH", "NE"):
            assert np.array_equal(back.maps[k][lit], b.maps[k][lit]), (a.name, k)
        assert np.array_equal(back.delay_quantiles[lit], b.delay_quantiles[lit]), a.name


def test_equi_angular_samples_follow_an_off_centre_lamp():
    """With few samples along each ray, samples evenly spaced in the angle seen from a lamp
    away from the gas's centre (n_angular) bring the scattered image closer to a
    well-sampled one."""
    grid = xm.RegularGrid(nx=24, ny=24, scale=2.2 * UAS_PER_RSUN / 24)

    def image(nc, nf, na):
        sysm = System3D(
            name="s", length_unit="Rsun", inclination=90.0,
            lamps=[Lamp(name="lamp", spectrum=LAMP, position=(0.0, 0.6, 0.0))],
            volumes=[Shell(name="gas", r_in=0.01, r_out=1.0, n0=1e10, absorption="none",
                           n_fine=nf)],
            extent=1.05, n_coarse=nc, n_angular=na, supersample_max=None, delay_bins=0,
            chunk=64)
        return sum(L.on_grid(grid).maps["NORM"] for L in _render(sysm, grid).layers
                   if L.name.startswith("s_gas"))

    ref = image(512, 256, 256)
    lit = ref > 1e-3 * ref.max()

    def err(f):
        return np.quantile(np.abs(f[lit] / ref[lit] - 1), 0.9)

    plain, angular = err(image(16, 12, 0)), err(image(16, 12, 16))
    assert angular < 0.7 * plain, (plain, angular)


def test_delay_distributions_are_converted_when_first_read(monkeypatch):
    """A render keeps its volumes' delay histograms; the first read of a layer's
    delay_quantiles converts every column bin of its volume at once, and copies, pickles
    and on_grid give the same values."""
    import copy
    import pickle

    from xrimodel.engine import system as system_mod

    calls = []
    real = system_mod.quantiles_from_hist
    monkeypatch.setattr(system_mod, "quantiles_from_hist",
                        lambda *a: calls.append(1) or real(*a))
    grid = xm.RegularGrid(nx=24, ny=24, scale=4.0 * UAS_PER_RSUN / 24)
    sysm = System3D(
        name="s", length_unit="Rsun", lamps=[Lamp(name="lamp", spectrum=LAMP)],
        volumes=[Shell(name="abs", r_in=0.2, r_out=0.3, n0=3e22 / (0.1 * RSUN_CM), scatter=0.0),
                 Shell(name="sc", r_in=0.5, r_out=1.0, n0=1e9, absorption="none")],
        extent=1.05, delay_bins=4)
    lay = [L for L in _render(sysm, grid).layers if L.name.startswith("s_sc")]
    assert len(lay) > 1 and all(L.delay_quantiles_deferred for L in lay)
    assert not calls
    twin, back = copy.deepcopy(lay[1]), lay[1].on_grid(grid)
    twin0 = copy.deepcopy(lay[0])
    assert back.delay_quantiles_deferred and twin0.delay_quantiles_deferred
    q0 = lay[0].delay_quantiles
    assert len(calls) == len(lay)  # every bin of the volume, once
    q1 = lay[1].delay_quantiles
    assert len(calls) == len(lay) and not lay[1].delay_quantiles_deferred
    assert q0.shape == (lay[0].grid.n, 5) and np.all(np.diff(q1, axis=1) >= 0)
    np.testing.assert_array_equal(twin.delay_quantiles, q1)
    assert twin.delay_quantiles is not q1
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(twin0)).delay_quantiles, q0)
    idx = grid.locate(lay[1].grid)
    np.testing.assert_array_equal(back.delay_quantiles[idx], q1)


@pytest.mark.parametrize("profile", ["uniform", "gaussian"])
def test_gas_torus_column_to_the_nucleus(profile):
    """Edge-on, the line of sight from the nucleus crosses the tube once along its
    diameter: NH = n0 2a (uniform) or n0 a sqrt(pi/2) erf(sqrt 2) (gaussian, sigma = a/2,
    cut at a), and NE = 1.2 NH; face-on there is no column."""
    from scipy.special import erf

    n0, a = 1e24 / (0.6 * RSUN_CM), 0.3
    nh = n0 * a * RSUN_CM * (2.0 if profile == "uniform" else np.sqrt(np.pi / 2) * erf(np.sqrt(2)))
    for inc, expect in ((90.0, nh), (0.0, 0.0)):
        system = System3D(name="s", length_unit="Rsun", inclination=inc,
                          lamps=[Lamp(name="lamp", spectrum=LAMP)],
                          volumes=[GasTorus(name="torus", r_major=1.0, r_minor=a, n0=n0,
                                            profile=profile)])
        m = _render(system, xm.RegularGrid(nx=8, ny=8, scale=40.0))
        lamp = m.layer("s_lamp")
        assert lamp.maps["NH"][0] == pytest.approx(expect, rel=1e-3, abs=1e18)
        assert lamp.maps["NE"][0] == pytest.approx(NE_PER_H * expect, rel=1e-3, abs=1e18)


def test_jet_to_counterjet_ratio():
    """Steady two-sided jet at 60 deg to the line of sight: the approaching side is
    brighter by ((1 + beta cos i) / (1 - beta cos i))^2."""
    gam, inc = 2.0, 60.0
    beta = np.sqrt(1 - 1 / gam**2)
    jet = Jet(name="jet", r0=0.05, r1=1.0, half_angle=10.0, index=0.0, lorentz=gam,
              emission={"spectrum": LAMP, "j0": 1.0}, n_fine=4096)
    system = System3D(name="s", length_unit="AU", inclination=inc, volumes=[jet], chunk=1024)
    m = _render(system, xm.RegularGrid(nx=128, ny=128, scale=16.0), distance_pc=1000.0)
    lay = [L for L in m.layers if L.name.startswith("s_jet_emit")]
    x, _ = lay[0].grid.centres()
    w = sum(L.maps["NORM"] for L in lay)
    mu = beta * np.cos(np.deg2rad(inc))
    assert w[x > 0].sum() / w[x < 0].sum() == pytest.approx(((1 + mu) / (1 - mu)) ** 2, rel=0.03)
    g = sum(L.maps["NORM"] * L.maps["G"] for L in lay)
    assert g[x > 0].sum() / w[x > 0].sum() == pytest.approx(1 / (gam * (1 - mu)), rel=1e-3)


@pytest.mark.parametrize("beta", [0.0, 0.1])
def test_sphere_reflection(beta):
    """A sphere lit by a distant lamp between it and the observer: at full phase
    mu_i = mu_e, so I = albedo C F / 2 and the flux is I pi R^2 / D^2; a mirror moving
    towards the observer shifts the light by (1 + beta) / (1 - beta)."""
    from xrimodel.engine.raytrace import REFLECTION_C

    d = 200.0
    star = Sphere(name="star", radius=1.0, albedo=0.5, reflection="grey",
                  velocity=(0.0, 0.0, beta * 2.99792458e5))
    system = System3D(name="s", length_unit="Rsun", bodies=[star], extent=1.05,
                      lamps=[Lamp(name="lamp", spectrum=LAMP, position=(0.0, 0.0, d),
                                  visible=False)], supersample=4)
    m = _render(system, xm.RegularGrid(nx=64, ny=64, scale=2.2 * UAS_PER_RSUN / 64))
    lay = m.layer("s_star")
    g = (lay.maps["NORM"] * lay.maps["G"]).sum() / lay.maps["NORM"].sum()
    assert g == pytest.approx((1 + beta) / (1 - beta), rel=1e-3)
    if beta == 0.0:
        nph = 4 * np.pi * (D_PC * PC_CM) ** 2 * build_spectrum(LAMP, xm.energy_grid()).photon_flux()
        i_r = 0.5 * REFLECTION_C * nph / (4 * np.pi * ((d - 1) * RSUN_CM) ** 2) / 2
        assert lay.mean_photon_flux() == pytest.approx(
            i_r * np.pi * RSUN_CM**2 / (D_PC * PC_CM) ** 2, rel=0.02)


def test_spot_flux_is_its_projected_area():
    """A polar spot of angular radius 30 deg facing the observer: flux = I pi (R sin 30)^2 / D^2."""
    i0 = 1e10
    star = Sphere(name="star", radius=1.0, reflection=None,
                  emission={"spectrum": LAMP, "spots": [{"lat": 90, "lon": 0, "radius": 30,
                                                         "intensity": i0}]})
    m = _render(System3D(name="s", length_unit="Rsun", bodies=[star], supersample=4),
                xm.RegularGrid(nx=64, ny=64, scale=2.2 * UAS_PER_RSUN / 64))
    expect = i0 * np.pi * (0.5 * RSUN_CM) ** 2 / (D_PC * PC_CM) ** 2
    assert _flux(m, "s_star_emit") == pytest.approx(expect, rel=0.02)


def test_loop_flux_is_its_emission_measure():
    """A flat loop (height 0) along 60 deg of a great circle: a torus segment of volume
    pi t^2 R omega (Pappus), flux j0 V / D^2."""
    j0, t = 1e5, 0.02
    loop = Loop(name="loop", r_star=1.0, foot1=(0, 0), foot2=(0, 60), height=0.0, thickness=t,
                emission={"spectrum": LAMP, "j0": j0}, n_fine=2048)
    m = _render(System3D(name="s", length_unit="Rsun", inclination=30.0, volumes=[loop],
                         chunk=1024), xm.RegularGrid(nx=96, ny=96, scale=2.4 * UAS_PER_RSUN / 96))
    vol = np.pi * (t * RSUN_CM) ** 2 * RSUN_CM * np.pi / 3
    assert _flux(m, "s_loop_emit") == pytest.approx(j0 * vol / (D_PC * PC_CM) ** 2, rel=0.03)


def test_clumping_conserves_mass():
    import jax.numpy as jnp

    rng = np.random.default_rng(1)
    u = rng.normal(size=(400000, 3))
    p = u / np.linalg.norm(u, axis=1, keepdims=True) * rng.uniform(1, 10, 400000)[:, None]
    fac = np.asarray(clump_factor({"f_vol": 0.1, "size": 0.05, "interclump": 0.05, "seed": 3},
                                  jnp.zeros(3), 1.0)(jnp.asarray(p)))
    assert fac.mean() == pytest.approx(1.0, rel=0.02)
    assert np.mean(fac > 1) == pytest.approx(0.1, rel=0.05)


def test_spec_round_trip(tmp_path):
    system = System3D(
        name="s", length_unit="Rsun", inclination=40.0, lamps=[Lamp(name="lamp", spectrum=LAMP)],
        bodies=[Sphere(name="star", centre=(2.0, 0.0, 0.0), radius=0.5)],
        volumes=[BetaWind(name="wind", star=(2.0, 0.0, 0.0), r_star=0.5, extent=3.0,
                          refine_body="star", clumping={"f_vol": 0.2, "size": 0.1},
                          focus={"towards": (0.0, 0.0, 0.0), "amp": 2.0, "width": 20.0})])
    sc = Scene(ra=0.0, dec=0.0, distance_pc=D_PC, grid=xm.RegularGrid(nx=12, ny=12, scale=12.0))
    sc.add(system)
    sc.add(ThinDisc("disc", {"kind": "gaussian_line", "e0": 6.4, "sigma": 0.005}, flux=1e-4,
                    mass_msun=1e4, r_out=40.0, inclination=60.0))
    m = sc.render()
    xm.write_model(m, tmp_path / "s.fits")
    m2 = Scene.from_spec(xm.read_model(tmp_path / "s.fits").spec).render()
    assert [L.name for L in m2.layers] == [L.name for L in m.layers]
    for a_, b_ in zip(m.layers, m2.layers):
        assert b_.mean_photon_flux() == pytest.approx(a_.mean_photon_flux(), rel=1e-9)


@pytest.mark.parametrize("e", [0.0, 0.6])
def test_kepler_orbit(e):
    """Vis-viva v^2 = G M (2/r - 1/a) for the relative orbit, Kepler's third law, and the
    centre of mass at rest at the origin."""
    from xrimodel.engine import KeplerOrbit
    from xrimodel.units import G_CGS, MSUN_G

    orb = KeplerOrbit(m1=1.4, m2=0.6, period_days=2.5, e=e, omega=40.0, length_unit="Rsun")
    s = orb.state(np.linspace(0, 1, 37))
    r = np.linalg.norm(s["r2"] - s["r1"], axis=-1) * RSUN_CM
    v = np.linalg.norm(s["v2"] - s["v1"], axis=-1) * 1e5
    gm, a = G_CGS * 2.0 * MSUN_G, orb.a * RSUN_CM
    assert np.allclose(v**2, gm * (2 / r - 1 / a), rtol=1e-9)
    assert (2 * np.pi * np.sqrt(a**3 / gm) / 86400) == pytest.approx(2.5, rel=1e-12)
    assert np.allclose(1.4 * s["r1"] + 0.6 * s["r2"], 0.0, atol=1e-9)
    assert np.allclose(1.4 * s["v1"] + 0.6 * s["v2"], 0.0, atol=1e-9)
    assert r.min() == pytest.approx(a * (1 - e), rel=1e-3)


def test_reusable_jit_never_reuses_stale_values():
    """A cached program is only reused when everything built into it matches: arrays
    closed over (passed as arguments), arrays inside a nested jit and small 0/1 arrays
    (built in, part of the key), and scalar literals (part of the program text)."""
    import jax
    import jax.numpy as jnp

    from xrimodel.engine.raytrace import reusable_jit

    x = jnp.linspace(0.0, 1.0, 5)

    def make(arr, inner, small, lit):
        arr, inner, small = jnp.asarray(arr), jnp.asarray(inner), jnp.asarray(small)

        def fn(v):
            w = jax.jit(lambda t: t * inner)(v)  # inner: a constant of the nested jaxpr
            return {"y": v * arr + w + small[0] + lit}

        return fn, lambda v: v * arr + v * inner + small[0] + lit

    cases = [([2.0] * 5, [3.0] * 5, [0.0, 1.0], 0.5), ([7.0] * 5, [3.0] * 5, [0.0, 1.0], 0.5),
             ([7.0] * 5, [4.0] * 5, [0.0, 1.0], 0.5), ([7.0] * 5, [4.0] * 5, [1.0, 1.0], 0.5),
             ([7.0] * 5, [4.0] * 5, [1.0, 1.0], 0.25)]
    for c in cases + cases[::-1]:
        fn, ref = make(*c)
        assert np.allclose(reusable_jit(fn, x)(x)["y"], ref(x), rtol=1e-14, atol=0)


def test_renders_reuse_the_compiled_tracer():
    """Scenes that differ only in parameter values share one compiled tracer, with the
    same maps as compiling for each scene alone."""
    from xrimodel.engine import raytrace, system

    def scene(n0, inc, r_lamp):
        lamp = Lamp(name="lamp", spectrum=LAMP, position=(r_lamp, 0.0, 0.0))
        gas = Shell(name="gas", r_in=0.05, r_out=1.0, n0=n0, index=1.0, absorption="neutral",
                    v_r=300.0, n_fine=48)
        sysm = System3D(name="s", length_unit="Rsun", inclination=inc, lamps=[lamp],
                        volumes=[gas], extent=1.05, supersample=1, chunk=256)
        return _render(sysm, xm.RegularGrid(nx=12, ny=12, scale=10.0))

    scene(1e11, 30.0, 0.1)  # trace and compile
    stats = dict(raytrace.reuse_stats)
    m = scene(2e11, 50.0, 0.2)
    new = {k: raytrace.reuse_stats[k] - stats[k] for k in stats}
    assert new == {"hits": 0, "misses": 0, "untraced": 2}  # column grid and tracer
    raytrace._REUSABLE.clear()
    raytrace._LIFTED.clear()
    misses = raytrace.reuse_stats["misses"]
    fresh = scene(2e11, 50.0, 0.2)
    assert raytrace.reuse_stats["misses"] - misses == 2
    for a, b in zip(m.layers, fresh.layers):
        assert a.name == b.name
        for k in b.maps:
            assert np.array_equal(a.maps[k], b.maps[k]), (a.name, k)
    lift = raytrace._lift
    try:  # as traced with its arrays built in, every time
        raytrace._lift = lambda *a: None
        raytrace._LIFTED.clear()
        traced = scene(2e11, 50.0, 0.2)
    finally:
        raytrace._lift = lift
        raytrace._LIFTED.clear()
    for a, b in zip(m.layers, traced.layers):
        for k in b.maps:
            np.testing.assert_allclose(a.maps[k], b.maps[k], rtol=1e-9, atol=0, err_msg=a.name + k)
    assert system._LITERAL_PARAMS  # exponents stay literals


_TABLE = np.array([1e10])  # read by the densities below, from the module's globals


@pytest.mark.parametrize("reads", [False, True])
def test_renders_see_arrays_changed_in_place(reads):
    """A render that skips tracing takes the arrays its code reaches as they are now; code
    that reads an array's value while tracing (here float()) is traced every time."""
    def density(p):
        n = float(_TABLE[0]) if reads else jnp.asarray(_TABLE)[0]
        return jnp.where(jnp.linalg.norm(p, axis=-1) < RSUN_CM, n, 0.0)

    def flux():
        gas = CustomVolume(name="gas", density=density, bound_radius=RSUN_CM, absorption="none",
                           n_fine=24)
        sysm = System3D(name="s", length_unit="Rsun", lamps=[Lamp(name="lamp", spectrum=LAMP)],
                        volumes=[gas], extent=1.05, supersample=1, delay_bins=0)
        m = _render(sysm, xm.RegularGrid(nx=8, ny=8, scale=60.0))
        return sum(L.mean_photon_flux() for L in m.layers if L.name.startswith("s_gas"))

    from xrimodel.engine import raytrace

    try:
        f1 = flux()
        _TABLE[0] = 2e10
        untraced = raytrace.reuse_stats["untraced"]
        f2 = flux()
    finally:
        _TABLE[0] = 1e10
    assert raytrace.reuse_stats["untraced"] - untraced == (0 if reads else 2)
    assert f1 > 0 and f2 == pytest.approx(2 * f1, rel=1e-9)


def _spot_star(grid, inclination=20.0, omega=2e-3, **kw):
    i0 = 1e10
    star = Sphere(name="star", radius=1.0, reflection=None, rotation={"omega": omega},
                  emission={"spectrum": LAMP, "spots": [{"lat": 90, "lon": 0, "radius": 30,
                                                         "intensity": i0}]})
    sysm = System3D(name="s", length_unit="Rsun", bodies=[star], inclination=inclination, **kw)
    m = _render(sysm, grid)
    return m.layer("s_star_emit").on_grid(grid), sysm._last["refined"], i0


@pytest.mark.parametrize("quadtree", [False, True])
def test_adaptive_supersampling_traces_more_rays_only_where_flagged(quadtree):
    """Refined pixels are exactly those of a uniform render at supersample_max, the
    others those of one at supersample; a spot's edges get refined, its flat middle and
    the empty sky do not."""
    half = 1.1 * UAS_PER_RSUN
    grid = (xm.QuadtreeGrid.refine(2 * half, lambda x, y, s: np.hypot(x, y) < half, max_level=5,
                                   min_level=4) if quadtree
            else xm.RegularGrid(nx=24, ny=24, scale=2 * half / 24))
    ada, refined, _ = _spot_star(grid)  # the default: 1, then 4 x 4 where needed
    lo, _, _ = _spot_star(grid, supersample=1, supersample_max=None)
    hi, _, _ = _spot_star(grid, supersample=4)
    assert 0 < refined.sum() < 0.5 * grid.n
    for k in ("NORM", "G", "SIGMA"):
        assert np.array_equal(ada.maps[k][refined], hi.maps[k][refined]), k
        assert np.array_equal(ada.maps[k][~refined], lo.maps[k][~refined]), k
    x, y = grid.centres()
    r = np.hypot(x, y) / UAS_PER_RSUN
    assert not refined[r > 1.2].any()  # empty sky
    assert refined[(lo.maps["NORM"] > 0) != (hi.maps["NORM"] > 0)].all()  # missed edges


def test_adaptive_supersampling_flux():
    """A polar spot facing the observer, flux I pi (R sin 30)^2 / D^2: adaptive refinement
    to 6 x 6 rays gives the flux of 6 x 6 rays everywhere at a fraction of the rays."""
    grid = xm.RegularGrid(nx=32, ny=32, scale=2.2 * UAS_PER_RSUN / 32)
    expect = 1e10 * np.pi * (0.5 * RSUN_CM) ** 2 / (D_PC * PC_CM) ** 2
    one, _, _ = _spot_star(grid, inclination=0.0, omega=0.0, supersample_max=None)
    ada, refined, _ = _spot_star(grid, inclination=0.0, omega=0.0, supersample=1, supersample_max=6)
    assert abs(one.mean_photon_flux() / expect - 1) > 0.01
    assert ada.mean_photon_flux() == pytest.approx(expect, rel=1e-3)
    assert 1 + refined.mean() * (36 - 1) < 4  # rays per pixel, against 36


def _shell_flux(grid_n=16, band=(0.5, 2.0), **kw):
    """Photon flux in a band (after absorption) scattered by a thick, absorbing shell
    round a lamp, rendered with the System3D options kw, and with the shell's options
    under "shell"."""
    sh = dict(name="gas", r_in=0.3, r_out=1.0, n0=1e12, absorption="neutral")
    sh.update(kw.pop("shell", {}))
    system = System3D(name="s", length_unit="Rsun", lamps=[Lamp(name="lamp", spectrum=LAMP)],
                      volumes=[Shell(**sh)], extent=2.0, delay_bins=0, **kw)
    grid = xm.RegularGrid(nx=grid_n, ny=grid_n, scale=2.2 * UAS_PER_RSUN / grid_n)
    return sum(xm.specmap_projection(L, edges=np.linspace(*band, 21))[1].sum()
               for L in _render(system, grid).layers if L.name.startswith("s_gas"))


def test_marching_only_where_there_is_gas():
    """A thick shell in a long ray: samples placed where the scout finds gas give the
    soft flux of many more samples everywhere."""
    fine = _shell_flux(n_coarse=2048, n_angular=192, shell={"n_fine": 384})
    assert _shell_flux(n_march=256) == pytest.approx(fine, rel=0.02)


def test_statistical_clumps():
    """Statistical clumps far thinner than a column bin absorb as the smooth gas does.
    Thick ones (here 10 to 30 absorption depths each in the soft band) give about the
    mean of placed clumps resolved by many samples."""
    assert _shell_flux(shell={"clumping": {"f_vol": 0.5, "size": 1e-4, "statistical": True}}) \
        == pytest.approx(_shell_flux(), rel=0.01)
    cl = {"f_vol": 0.1, "size": 0.1}
    placed = np.mean([_shell_flux(n_coarse=1024, chunk=1024,
                                  shell={"clumping": dict(cl, seed=s), "n_fine": 768})
                      for s in range(3)])
    stat = _shell_flux(shell={"clumping": dict(cl, statistical=True)})
    assert stat == pytest.approx(placed, rel=0.4)
