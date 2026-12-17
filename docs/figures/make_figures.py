"""Draw the figures of the README and docs/ from their own code blocks.

Run from the repository root:

    python docs/figures/make_figures.py

Each page's Python blocks run in order, in a temporary folder, as a reader would run
them. The figures are drawn from the objects the blocks leave behind and written next to
this script.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle

try:  # XSPEC models are optional; without the library, approximate templates are used
    import xspectrampoline  # noqa: F401
except Exception:  # noqa: BLE001 - it raises its own error without libXSPEC
    sys.modules["xspectrampoline"] = None

from xrimodel.format.layers import PhotonLayer, SeparableLayer, SpecCubeLayer, SpecMapLayer

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# colours: one-hue blue ramp for magnitude, blue-grey-red for a signed shift, and the
# first categorical slots for series
BLUES = LinearSegmentedColormap.from_list("blues", [
    "#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SHIFT = LinearSegmentedColormap.from_list("shift", [
    "#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8f1d1e"])
SERIES = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

mpl.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "axes.titlesize": 11,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
    "savefig.dpi": 110, "savefig.bbox": "tight", "figure.facecolor": "white",
    "lines.linewidth": 2.0, "image.interpolation": "nearest",
})


def run_blocks(page: str, skip=()) -> list[dict]:
    """Run the Python blocks of ``page`` (relative to the repository) in order, in one
    namespace, skipping blocks that contain any text in ``skip``. Returns the namespace
    after each block that ran."""
    text = (ROOT / page).read_text()
    blocks = [b for b in re.findall(r"```python\n(.*?)```", text, re.DOTALL)
              if not any(t in b for t in skip)]
    ns = {"__name__": "__docs__"}
    after = []
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        here = os.getcwd()
        os.chdir(tmp)
        try:
            for b in blocks:
                exec(compile(b, page, "exec"), ns)  # noqa: S102 - the docs' own code
                after.append(dict(ns))
        finally:
            os.chdir(here)
    return after


def extent(grid):
    """imshow extent of a regular grid: East to the left, North up (uas)."""
    hx, hy = grid.nx / 2 * grid.scale, grid.ny / 2 * grid.scale
    return [grid.x0 + hx, grid.x0 - hx, grid.y0 - hy, grid.y0 + hy]


def sky_image(model, grid):
    """Photon flux per pixel of every layer with an image on ``grid``, and the positions
    and names of point sources."""
    img = np.zeros(grid.n)
    points = []
    for lay in model.layers:
        if isinstance(lay, SpecMapLayer):
            try:
                img += lay.on_grid(grid).maps["NORM"]
            except ValueError:  # a lamp: one tiny pixel, drawn as a point
                points.append((lay.grid.x0, lay.grid.y0, lay.name))
        elif isinstance(lay, SeparableLayer) and lay.grid is not None:
            w = np.asarray(lay.image, float)
            img += lay.mean_photon_flux() * w / w.sum()
        elif isinstance(lay, SeparableLayer):
            points.append((lay.x, lay.y, lay.name))
        elif isinstance(lay, (SpecCubeLayer, PhotonLayer)):
            continue
    return img, points


def draw_sky(ax, model, grid, decades=4, label_points=True, unit="uas"):
    img, points = sky_image(model, grid)
    top = img.max()
    shown = np.where(img > top * 10.0**-decades, img, np.nan)
    k = 1e-3 if unit == "mas" else 1.0
    im = ax.imshow(grid.to_image(shown), origin="lower", extent=[e * k for e in extent(grid)],
                   cmap=BLUES, norm=LogNorm(top * 10.0**-decades, top))
    for x, y, name in points:
        ax.plot(x * k, y * k, marker="o", ms=8, mfc="none", mec=INK, mew=1.5)
        if label_points:
            ax.annotate(name, (x * k, y * k), xytext=(7, 5), textcoords="offset points",
                        color=INK)
    ax.set_xlabel(f"East offset ({unit})")
    ax.set_ylabel(f"North offset ({unit})")
    ax.set_aspect("equal")
    return im


def label_lines(ax, lines):
    """Name each line at its right end, in the text colour."""
    for line in lines:
        x, y = line.get_xdata(), line.get_ydata()
        ax.annotate(line.get_label(), (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK)


def readme_quickstart():
    ns = run_blocks("README.md")[-1]
    model = ns["scene"].render()  # the block writes its model to a file without keeping it
    photons = ns["photons"]
    disc = model.layer("fe_line")
    g = disc.grid

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(10.5, 4), width_ratios=[1, 1.4],
                                 gridspec_kw={"wspace": 0.45})
    gmap = np.where(disc.maps["NORM"] > 0, disc.maps["G"], np.nan)
    lo, hi = np.nanmin(gmap), np.nanmax(gmap)
    im = a0.imshow(g.to_image(gmap), origin="lower", extent=extent(g), cmap=SHIFT,
                   norm=TwoSlopeNorm(1.0, min(lo, 0.999), max(hi, 1.001)))
    a0.set_xlim(60, -60)
    a0.set_ylim(-60, 60)
    a0.set_xlabel("East offset (uas)")
    a0.set_ylabel("North offset (uas)")
    a0.set_title("Energy shift of the disc's line", loc="left")
    fig.colorbar(im, ax=a0, label="G = observed / rest-frame energy", shrink=0.85)

    edges = np.arange(0.0, 86400.0 + 1, 900.0)
    lines = []
    for k, name in enumerate(["corona", "fe_line"]):
        sel = photons.layer == photons.layer_names.index(name)
        rate, _ = np.histogram(photons.time[sel], edges)
        (ln,) = a1.plot(0.5 * (edges[1:] + edges[:-1]) / 3600, rate / rate.mean(),
                        color=SERIES[k], label=name, lw=1.5)
        lines.append(ln)
    a1.legend(loc="upper left", ncol=2)
    a1.set_ylim(0.2, 2.5)
    a1.set_xlabel("Time (h)")
    a1.set_ylabel("Photon rate / mean")
    a1.set_title("Light curves: the line follows the corona", loc="left")
    a1.grid(axis="y", color=GRID, lw=0.8)
    fig.savefig(OUT / "readme_quickstart.png")
    plt.close(fig)


def models_figures():
    ns = run_blocks("docs/models.md")[-1]
    scene, model, photons = ns["scene"], ns["model"], ns["photons"]

    # the sky image of the page's final model
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = draw_sky(ax, model, scene.grid)
    ax.annotate("halo", (20, 0), xytext=(20, 26), color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("disc", (-20, -22), xytext=(-34, -40), color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_title("The model's photon flux", loc="left")
    fig.colorbar(im, ax=ax, label="photon s$^{-1}$ cm$^{-2}$ per pixel", shrink=0.9)
    fig.savefig(OUT / "models_sky.png")
    plt.close(fig)

    # light curves of the sampled photons: a constant layer and one that follows a driver
    edges = np.arange(0.0, 86400.0 + 1, 1800.0)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    lines = []
    for k, name in enumerate(["core", "flare"]):
        sel = photons.layer == photons.layer_names.index(name)
        rate, _ = np.histogram(photons.time[sel], edges)
        (ln,) = ax.plot(0.5 * (edges[1:] + edges[:-1]) / 3600, rate / 1.8, color=SERIES[k],
                        label=name, lw=1.5)
        lines.append(ln)
    label_lines(ax, lines)
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Photons per ks")
    ax.set_title("Sampled photons: core is constant, flare follows its driver", loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_ylim(0, None)
    fig.savefig(OUT / "models_lightcurves.png")
    plt.close(fig)

    # the disc's transfer function
    psi = ns["psi"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    im = ax.imshow(np.where(psi > 0, psi, np.nan), origin="lower", aspect="auto",
                   extent=[0.0, 30.0, 4.5, 7.5], cmap=BLUES,
                   norm=LogNorm(psi.max() * 1e-3, psi.max()))
    ax.set_xlabel("Delay (ks)")
    ax.set_ylabel("Energy (keV)")
    ax.set_title("Transfer function of the disc's iron line", loc="left")
    fig.colorbar(im, ax=ax, label="photon s$^{-1}$ cm$^{-2}$ per bin")
    fig.savefig(OUT / "models_transfer.png")
    plt.close(fig)

    # the quadtree's cells
    grid = ns["grid"]
    x, y = grid.centres()
    s = grid.sizes()
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    for xi, yi, si in zip(x, y, s):
        ax.add_patch(Rectangle((xi - si / 2, yi - si / 2), si, si, fill=False, ec="#2370cd",
                               lw=0.5))
    half = grid.root_size / 2
    ax.set_xlim(half, -half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.set_xlabel("East offset (uas)")
    ax.set_ylabel("North offset (uas)")
    ax.set_title(f"A quadtree grid: {grid.n} cells", loc="left")
    fig.savefig(OUT / "models_quadtree.png")
    plt.close(fig)


def scenes_figures():
    agn, cyg = run_blocks("docs/scenes.md", skip=["enable_compilation_cache()"])
    refinement(agn)
    column_bins(cyg)
    ns = agn
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = draw_sky(ax, ns["model"], ns["scene"].grid, decades=6, unit="mas")
    ax.set_title("AGN: torus and ionisation cones", loc="left")
    fig.colorbar(im, ax=ax, label="photon s$^{-1}$ cm$^{-2}$ per pixel", shrink=0.9)
    fig.savefig(OUT / "scenes_agn.png")
    plt.close(fig)

    ns = cyg
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = draw_sky(ax, ns["model"], ns["scene"].grid, decades=5)
    ax.set_title("Cyg X-1 at phase 0.5", loc="left")
    fig.colorbar(im, ax=ax, label="photon s$^{-1}$ cm$^{-2}$ per pixel", shrink=0.9)
    fig.savefig(OUT / "scenes_cygx1.png")
    plt.close(fig)


def ray_sampling():
    """One ray through a shell, past a lamp, ending on a body, with the three sample sets
    placed as the renderer places them (fewer samples than the defaults, to be seen)."""
    S, y_ray = 1.25, 0.2                                  # ray half-length, impact parameter
    lamp = np.array([-0.35, 0.62])
    body_c, body_r = np.array([-0.62, 0.08]), 0.24
    shell_r = 1.0
    s_front = body_c[0] + np.sqrt(body_r**2 - (y_ray - body_c[1]) ** 2)

    coarse = np.linspace(S, -S, 20)
    u = (np.arange(10) + 0.5) / 10                        # equi-angular, from the lamp
    h = abs(lamp[1] - y_ray)
    th_a, th_b = np.arctan((-S - lamp[0]) / h), np.arctan((S - lamp[0]) / h)
    angular = lamp[0] + h * np.tan(th_a + (th_b - th_a) * u)
    half = np.sqrt(shell_r**2 - y_ray**2)                 # fine: t^2 steps about the anchor
    t2 = (np.arange(1, 9) / 8) ** 2
    fine = np.concatenate([half * t2, -half * t2, [0.0]])

    fig, (ax, st) = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.3, 1], "hspace": 0.08})
    ax.add_patch(plt.Circle((0, 0), shell_r, color="#cce3fd", zorder=0))
    ax.add_patch(plt.Circle(body_c, body_r, color="#666666", zorder=2))
    ax.annotate("volume (shell)", (0.55, -0.75), color=INK)
    ax.annotate("body", body_c + [0, -0.38], color=INK, ha="center")
    ax.plot(*lamp, marker="*", ms=16, color="#f2a600", mec=INK, mew=0.8, zorder=4)
    ax.annotate("lamp", lamp + [0.06, 0.05], color=INK)
    ax.annotate("", (S + 0.25, y_ray), (s_front, y_ray), zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    ax.plot([-S, s_front], [y_ray, y_ray], color=INK2, lw=1.0, ls=":", zorder=3)
    ax.annotate("to the observer", (S + 0.25, y_ray + 0.08), color=INK, ha="right")
    p = np.array([0.45, y_ray])                            # one sample, lit by the lamp
    ax.annotate("", p, lamp, arrowprops=dict(arrowstyle="-|>", color="#f2a600", lw=1.2))
    ax.annotate("light from the lamp", (lamp + p) / 2 + [0.08, 0.05], color=INK2)
    ax.set_xlim(-S - 0.05, S + 0.3)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Sampling one ray", loc="left")

    rows = [("coarse: even along the ray", coarse, "#666666"),
            ("angular: even in angle from the lamp", angular, "#f47230"),
            ("fine: clustered in the volume", fine, "#257de0")]
    for k, (name, pts, colour) in enumerate(rows):
        y = 2 - k
        used = pts > s_front
        st.plot(pts[used], np.full(used.sum(), y), "|", ms=14, mew=2, color=colour)
        st.plot(pts[~used], np.full((~used).sum(), y), "|", ms=14, mew=1, color=colour,
                alpha=0.25)
        st.annotate(name, (S + 0.08, y), color=INK, fontsize=9, va="center",
                    annotation_clip=False)
    st.axvspan(-S - 0.05, s_front, color="#efefef", zorder=0)
    st.annotate("behind the body:\nnot used", (-S + 0.02, -0.85), color=INK2, fontsize=9)
    st.set_ylim(-1, 2.6)
    st.set_yticks([])
    st.spines["left"].set_visible(False)
    st.set_xlabel("Position along the ray (towards the observer)")
    fig.savefig(OUT / "ray_sampling.png")
    plt.close(fig)


def scattering_geometry():
    lamp, gas = np.array([0.0, 0.0]), np.array([1.6, 1.0])
    obs = np.array([1.0, 0.0])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(*lamp, marker="*", ms=18, color="#f2a600", mec=INK, mew=0.8, zorder=4)
    ax.annotate("lamp", lamp + [-0.05, -0.28], color=INK, ha="center")
    ax.add_patch(plt.Circle(gas, 0.09, color="#257de0", zorder=4))
    ax.annotate("gas", gas + [0.0, 0.18], color=INK, ha="center")
    ax.annotate("", gas, lamp, arrowprops=dict(arrowstyle="-|>", color="#f2a600", lw=2,
                                               shrinkB=7))
    ax.annotate("", gas + 1.5 * obs, gas, arrowprops=dict(arrowstyle="-|>", color="#257de0",
                                                          lw=2, shrinkA=7))
    ax.annotate("", lamp + 3.1 * obs, lamp, arrowprops=dict(arrowstyle="-|>", color=INK2,
                                                            lw=1.2, ls="--"))
    d = gas - lamp
    a0 = np.degrees(np.arctan2(d[1], d[0]))
    ax.add_patch(mpl.patches.Arc(gas, 0.7, 0.7, theta1=0, theta2=a0, color=INK, lw=1))
    ax.annotate("$\\theta$", gas + [0.42, 0.1], color=INK, fontsize=12)
    ax.plot([gas[0], gas[0] + 0.6 * d[0] / np.hypot(*d)], [gas[1], gas[1] + 0.6 * d[1] / np.hypot(*d)],
            color=INK2, lw=0.8, ls=":")
    ax.annotate("1. absorbed by the column\n    between lamp and gas", (1.0, 0.8), color=INK,
                ha="right")
    ax.annotate("2. scattered towards the observer,\n    weighted by 3/4 (1 + cos$^2\\theta$)",
                gas + [0.15, 0.25], color=INK)
    ax.annotate("3. absorbed by the column in front", gas + [0.3, -0.25], color=INK)
    ax.annotate("direct light: arrives before the scattered light,\nwhose path is longer",
                lamp + [1.0, -0.35], color=INK2)
    ax.set_xlim(-1.2, 4.6)
    ax.set_ylim(-0.75, 1.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Scattering a lamp's light towards the observer", loc="left")
    fig.savefig(OUT / "scattering_geometry.png")
    plt.close(fig)


def thomson_law():
    th = np.linspace(0, 180, 361)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    (a,) = ax.plot(th, 0.75 * (1 + np.cos(np.radians(th)) ** 2), color=SERIES[0],
                   label="Thomson: 3/4 (1 + cos$^2\\theta$)")
    (b,) = ax.plot(th, np.ones_like(th), color=SERIES[1], label="isotropic")
    ax.annotate(a.get_label(), (60, 1.35), color=INK)
    ax.annotate(b.get_label(), (100, 1.04), color=INK)
    ax.set_xlim(0, 180)
    ax.set_ylim(0, 1.7)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xlabel("Scattering angle $\\theta$ (deg)")
    ax.set_ylabel("Scattered intensity / isotropic")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_title("Electrons scatter forwards and backwards more than sideways", loc="left")
    fig.savefig(OUT / "thomson_law.png")
    plt.close(fig)


def refinement(ns):
    """Which pixels of the AGN render got 4 x 4 rays."""
    system, grid = ns["agn"], ns["scene"].grid
    refined = np.asarray(system._last["refined"], bool)
    img, _ = sky_image(ns["model"], grid)
    lit = img > img.max() * 1e-6
    k = 1e-3
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.imshow(grid.to_image(np.where(lit, 1.0, np.nan)), origin="lower",
              extent=[e * k for e in extent(grid)], cmap=LinearSegmentedColormap.from_list(
                  "lit", ["#e7e7e7", "#e7e7e7"]), vmin=0, vmax=1)
    ax.imshow(grid.to_image(np.where(refined, 1.0, np.nan)), origin="lower",
              extent=[e * k for e in extent(grid)], cmap=LinearSegmentedColormap.from_list(
                  "ref", ["#f47230", "#f47230"]), vmin=0, vmax=1)
    frac = refined.mean()
    ax.legend(handles=[Rectangle((0, 0), 1, 1, color="#e7e7e7", label="1 ray (lit pixels)"),
                       Rectangle((0, 0), 1, 1, color="#f47230", label="4 x 4 rays")],
              loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.set_xlabel("East offset (mas)")
    ax.set_ylabel("North offset (mas)")
    ax.set_title(f"Pixels traced again: {frac:.1%} of the image", loc="left")
    fig.savefig(OUT / "refinement.png")
    plt.close(fig)


def column_bins(ns):
    """Cyg X-1's wind, one panel per column bin."""
    model, grid = ns["model"], ns["scene"].grid
    wind = [lay for lay in model.layers if re.fullmatch(r"cygx1_wind\d+", lay.name)]
    maps = [lay.on_grid(grid) for lay in wind]
    top = max(m.maps["NORM"].max() for m in maps)
    norm = LogNorm(top * 1e-4, top)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), sharex=True, sharey=True,
                             gridspec_kw={"wspace": 0.08, "hspace": 0.3})
    for ax, m in zip(axes.flat, maps):
        f = m.maps["NORM"]
        nh = np.sum(f * m.maps["NH"]) / f.sum()
        im = ax.imshow(grid.to_image(np.where(f > top * 1e-4, f, np.nan)), origin="lower",
                       extent=extent(grid), cmap=BLUES, norm=norm)
        e = int(np.floor(np.log10(nh)))
        ax.set_title(f"NH ~ {nh / 10**e:.1f}e{e} cm$^{{-2}}$", fontsize=9, loc="left")
        ax.set_aspect("equal")
    for ax in axes.flat[len(maps):]:
        ax.axis("off")
    for ax in axes[1]:
        ax.set_xlabel("East (uas)")
    for ax in axes[:, 0]:
        ax.set_ylabel("North (uas)")
    fig.colorbar(im, ax=axes, label="photon s$^{-1}$ cm$^{-2}$ per pixel", shrink=0.8)
    fig.suptitle("Cyg X-1's wind, split by the column in front of its light", x=0.1,
                 ha="left", color=INK, fontsize=11)
    fig.savefig(OUT / "column_bins.png")
    plt.close(fig)


if __name__ == "__main__":
    ray_sampling()
    scattering_geometry()
    thomson_law()
    readme_quickstart()
    models_figures()
    scenes_figures()
    print("figures written to", OUT)
