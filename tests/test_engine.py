import numpy as np
import pytest

pytest.importorskip("jax")

import xrimodel as xm
from xrimodel.engine import GaussianBlob, PointSource, Scene, ThinDisc


def _scene(pa=30.0, inc=60.0):
    sc = Scene(ra=266.4, dec=-29.0, distance_pc=8178.0, grid=xm.RegularGrid(64, 64, 4.0))
    sc.add(PointSource("pt", {"kind": "powerlaw", "gamma": 2.0, "norm": 1e-3}, x=3.0))
    sc.add(GaussianBlob("blob", {"kind": "blackbody", "kt": 0.3, "norm": 1e-3}, sigma=10.0, x=20.0))
    sc.add(ThinDisc("disc", {"kind": "gaussian_line", "e0": 6.4, "sigma": 0.005}, flux=1e-4,
                    mass_msun=4.3e6, r_out=40.0, inclination=inc, position_angle=pa))
    return sc


def test_disc_flux_and_kinematics():
    pa = 30.0
    m = _scene(pa=pa).render()
    d = m.layer("disc").maps
    assert d["NORM"].sum() == pytest.approx(1e-4)
    on = d["NORM"] > 0
    assert d["G"][on].min() < 0.9 and d["G"][on].max() > 1.1
    # red- and blueshifted sides lie on opposite ends of the projected major axis
    x, y = m.layer("disc").grid.centres()
    blue, red = on & (d["G"] > 1.05), on & (d["G"] < 0.95)
    sep = np.array([x[blue].mean() - x[red].mean(), y[blue].mean() - y[red].mean()])
    major = np.array([np.sin(np.deg2rad(pa)), np.cos(np.deg2rad(pa))])
    assert abs(sep @ major) / np.linalg.norm(sep) > 0.95


def test_disc_delays_increase_towards_far_side():
    pa = 0.0  # major axis North-South, so the minor axis is East-West
    m = _scene(pa=pa).render()
    d = m.layer("disc").maps
    x, _ = m.layer("disc").grid.centres()
    on = d["NORM"] > 0
    corr = np.corrcoef(x[on], d["DELAY"][on])[0, 1]
    assert abs(corr) > 0.8  # delay tracks the minor-axis coordinate
    rg_c = 6.674e-8 * 4.3e6 * 1.988e33 / 2.998e10**3
    assert d["DELAY"].max() < (np.hypot(40, 10) + 40 + 10) * rg_c


def test_gaussian_blob_normalised_image():
    m = _scene().render()
    blob = m.layer("blob")
    x, y = blob.grid.centres()
    w = blob.image / blob.image.sum()
    assert (w * x).sum() == pytest.approx(20.0, abs=0.05)
    assert np.sqrt((w * (y - (w * y).sum()) ** 2).sum()) == pytest.approx(10.0, rel=0.03)


def test_enable_compilation_cache(tmp_path, monkeypatch):
    import jax

    from xrimodel.engine import enable_compilation_cache

    old = (jax.config.jax_compilation_cache_dir,
           jax.config.jax_persistent_cache_min_compile_time_secs)
    try:
        assert enable_compilation_cache(tmp_path / "c") == tmp_path / "c"
        assert jax.config.jax_compilation_cache_dir == str(tmp_path / "c")
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
        assert enable_compilation_cache() == tmp_path / "xdg" / "xrimodel" / "jax"
        assert (tmp_path / "xdg" / "xrimodel" / "jax").is_dir()
    finally:
        jax.config.update("jax_compilation_cache_dir", old[0])
        jax.config.update("jax_persistent_cache_min_compile_time_secs", old[1])


def test_table_spectrum_conserves_photons():
    from xrimodel.engine.spec import build_spectrum

    src = build_spectrum({"kind": "powerlaw", "gamma": 2.0}, np.geomspace(0.1, 20.0, 301))
    spec = {"kind": "table", "edges": src.edges.tolist(), "values": src.values.tolist(),
            "reflect_as": {"kind": "powerlaw", "gamma": 2.0}}
    out = build_spectrum(spec, np.linspace(0.5, 10.0, 96))
    assert np.isclose(out.photon_flux(), src.photon_flux(0.5, 10.0), rtol=1e-12)


def test_reflect_as_templates():
    from xrimodel.engine.system import reflection_templates

    e = np.geomspace(0.1, 20.0, 201)
    spec = {"kind": "powerlaw", "gamma": 2.0, "reflect_as": {
        "kind": "templates", "mu_edges": [0.0, 0.5, 1.0], "edges": e.tolist(),
        "values": [np.ones(200).tolist(), (2 * np.ones(200)).tolist()]}}
    tm, mu = reflection_templates(np.linspace(1.0, 10.0, 10), spec, None, None)
    assert np.allclose(mu, [0.0, 0.5, 1.0]) and np.allclose(tm[1].values, 2.0)
