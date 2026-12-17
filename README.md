# xrimodel

Spectral-timing source models for X-ray interferometry. Models are built from components,
stored as **extended SIMPUT** FITS files, and sampled into photon lists (time, position,
energy) for simulators such as [XRISALIS](https://github.com/X-ray-interferometry/XRISALIS).

* `xrimodel.format` (numpy + astropy only): layers, drivers, grids, file I/O, photon sampler.
  This is all a simulator needs.
* `xrimodel.engine` (needs JAX): a `Scene` of components that renders to a model.
* `xrimodel.adapters`: XSPEC models via [xspectrampoline](https://pypi.org/project/xspectrampoline/)
  (no HEASoft needed); energy-delay transfer functions for [nDspec](https://ndspec.readthedocs.io).

Status: 0.1, first cut. See `docs/format.md` for the file format and `docs/roadmap.md` for
what comes next.

## Install

```bash
pip install -e ".[dev]"          # format + engine + tests
pip install -e ".[engine]"       # without test tools
pip install xspectrampoline      # optional: XSPEC models and tbabs absorption (GPL-3)
```

## Layer types

| Layer | Holds | Use for |
| --- | --- | --- |
| `SeparableLayer` | image x spectrum (point if no image) | point sources, simple extended sources; plain SIMPUT |
| `SpecMapLayer` | rest-frame templates + per-pixel `NORM`, `G`, `DELAY`, `SIGMA`, `NH`, `TIDX` | discs, winds, binaries; kerrz/Gradus maps |
| `SpecCubeLayer` | dense flux per pixel and energy bin | external simulations |
| `PhotonLayer` | pre-sampled photons | Monte Carlo codes, real data |

Any layer can follow a named **driver**: a `LightCurve` (time or periodic phase) or a
`PSDDriver` (power spectrum + seed). SpecMap layers add a per-pixel `DELAY`, or a whole
per-pixel delay distribution (`delay_quantiles`, which `System3D` fills for gas), so
reprocessed emission follows its driver with light-travel delays. Grids are `RegularGrid` or adaptive
`QuadtreeGrid`.

## Example

```python
import numpy as np
import xrimodel as xm
from xrimodel.engine import Scene, PointSource, ThinDisc

scene = Scene(ra=266.41683, dec=-29.00781, distance_pc=8178.0,
              grid=xm.RegularGrid(nx=160, ny=160, scale=1.5))          # 1.5 uas pixels
f = np.geomspace(1e-5, 2e-2, 400)
scene.add_driver(xm.PSDDriver(f, xm.broken_powerlaw_psd(f, rms=0.4, f_break=2e-4),
                              name="corona", seed=42))
scene.add(PointSource("corona", {"kind": "powerlaw", "gamma": 2.0, "norm": 2e-3}, driver="corona"))
scene.add(ThinDisc("fe_line", {"kind": "gaussian_line", "e0": 6.4, "sigma": 0.003}, flux=3e-4,
                   mass_msun=4.3e6, r_out=30, inclination=60, position_angle=30, driver="corona"))

xm.write_model(scene.render(), "model.fits")
photons = xm.sample_photons(xm.read_model("model.fits"), 0.0, 86400.0, area=100.0, rng=1)
image = photons.to_xrisalis_image()   # for the current XRISALIS API
```

`examples/quickstart.py` runs this and plots the disc's G map, the photon spectrum and the
light curves (the line lags the corona).

Photons come in no particular order; `sample_photons(..., sort=True)` orders them by arrival
time, which costs a sort of the whole list. `area` may also be an `xm.EffectiveArea` (e.g. a
total ARF), so that only the photons it collects are drawn.

## 3-D scenes

`System3D` composes a scene from named parts in a 3-D frame (a length unit, inclination,
sky position angle and offset) and ray-marches it along the line of sight:

* **lamps**: point X-ray sources, which also illuminate everything else;
* **bodies** (opaque): `Sphere` (rotating, with emitting spots), `RocheLobe`, `FlaredDisc`
  (any axis), `Torus`. The front-most body hides what is behind it; visible surfaces
  reflect the lamps (pexmon or approximate templates by emission angle, or grey) and may
  emit their own light;
* **volumes** (optically thin): `BetaWind` (focused and/or clumped), `Shell`, `GasTorus`
  (a torus of absorbing gas: transmission through a Compton-thick or clumpy torus), `BiCone`,
  `Jet` (Lorentz factor, counter-jet, knots), `Loop` (coronal loops). They scatter and
  reprocess the lamps' light (with emission lines), absorb (neutral, ionisation threshold
  or none), and may emit. An emitting volume can itself illuminate the scene, as seeded
  point illuminators drawn from its emissivity;
* `CustomBody` / `CustomVolume` take your own JAX functions (rendered, but not written to
  the ModelSpec).

Pixels are traced adaptively: a first pass of `supersample` x `supersample` rays per
pixel (default 1) finds the pixels where more rays would matter (an emitter's brightness
varies or bends there by more than `refine_tol`, default 5%, or its Doppler factor by more
than `refine_dg`, default 1e-4) and traces only those again with `supersample_max` x
`supersample_max` rays (default 4). On the AGN and Cyg X-1 examples that refines 2-3% of
the pixels (~1.2-1.4 rays per pixel) and matches uniform 4 x 4 to 0.1% in every layer's
flux, where uniform 2 x 2 misses Cyg X-1's disc by 0.5% and the AGN's BLR by 13%, at about
half its cost. `supersample_max=None` traces every pixel with `supersample` x `supersample`
rays. Structure that no first-pass ray touches is not found, so the grid should resolve
the smallest features.

Shadows and the absorbing column between each illuminator and every emitter come from a
precomputed grid around the illuminator; those columns are added to the emitter's NH
(absorbing gas) and NE (all electrons: Klein-Nishina scattering out of the line of sight).
Gas is split into layers by that column, in bins half a decade wide (`nh_bins`). A pixel
sees gas at many columns, so each bin's NH is the column that gives its light's mean
transmission where the bin's columns reach one absorption depth, not the mean column,
which would make soft X-rays too faint wherever columns vary. Against 61 narrow bins, the
AGN example's soft bands are within ~6% (the mean column over decade-wide bins was off by
up to 53%).
Each layer is stored only on the part of the scene grid where it has light (`crop`): a
window of a regular grid, the lit leaves of a quadtree. A clumpy BLR's layers then take a
few pixels each instead of a full map, which halves the AGN example's file (37 to 19 MB at
8 bins). `layer.on_grid(scene.grid)` puts a layer back on the full grid, to add maps
across layers.
Every emitter carries Doppler factors (including the lamps' own motion), light-travel
delays and columns, and reprocessed layers follow their illuminator's driver.

```python
from xrimodel.engine import BiCone, Lamp, Scene, Shell, System3D, Torus

agn = System3D(name="agn", length_unit="pc", inclination=50.0, node_pa=30.0,
               lamps=[Lamp(name="corona", spectrum={"kind": "powerlaw", "gamma": 1.8,
                                                    "norm": 0.02})],
               bodies=[Torus(name="torus", r_major=0.6, r_minor=0.3)],
               volumes=[BiCone(name="cones", r_in=0.05, r_out=3.0, half_angle=35.0,
                               n0=3e4, index=2.0, absorption="none")])
scene = Scene(ra=182.64, dec=39.41, distance_pc=15e6,
              grid=xm.RegularGrid(nx=200, ny=200, scale=220.0))
scene.add(agn)
model = scene.render()   # layers agn_corona, agn_torus, agn_cones<k> (one per column bin)
```

`examples/agn.py` adds a clumpy broad-line region and plots the images. Scattered light
follows the Thomson angular law 3/4 (1 + cos² θ), so a bicone looks brighter face-on than
edge-on; fluorescent lines are isotropic and, for a volume that also scatters, come in
their own layers (`agn_blr_lines0..3`). The renderer warns when the electron-scattering
optical depth along a ray exceeds ~0.3, where the single-scattering treatment stops being
accurate.

### An X-ray binary

`XRBinary` is a `System3D` preset: a Roche-lobe donor, a flared disc and a point-like
corona, plus the donor's beta-law wind (optionally focused towards the compact object,
`focus_amp`, and clumped, `clump_f_vol`). The front-most
body hides what is behind it, every emitter is absorbed by the wind column in front of it,
the disc shadows the donor from the corona, and reflected and scattered light is
normalised from the corona's photon luminosity. It renders into SpecMap layers with
Doppler, delay, column and emission-angle (pexmon template) maps:

```python
from xrimodel.engine import Scene, XRBinary

scene = Scene(ra=299.590315, dec=35.201604, distance_pc=2220.0,
              grid=xm.RegularGrid(nx=320, ny=320, scale=1.0))
scene.add(XRBinary("cygx1", {"kind": "powerlaw", "gamma": 1.7, "norm": 2.0}, phase=0.5))
model = scene.render()   # layers: cygx1_corona, _disc_bb, _star, _disc, _wind<k>
```

The wind is split into layers by the absorbing column in front of the emission, so each
layer's per-pixel NH stays accurate. The disc's reflection comes from within ~1 uas of the
compact object: use a `QuadtreeGrid` refined towards it for accurate disc fluxes.
`examples/cygx1.py` rebuilds Cyg X-1 (Miller-Jones et al. 2021 system parameters) at
three orbital phases in a few minutes.

The first `render` of a scene compiles its ray tracer (~1-2 s). Later renders in the same
process reuse it when only parameter values change (orbital phase, inclination, densities,
sizes, masses, distance, spectra): what is compiled depends on the scene's structure (its
parts and their options, grid chunk and sample counts) and on the density and velocity
exponents (`index`, `beta`, `flare`), which stay built in for speed. They also skip
tracing it: the arrays its code reaches become inputs of the program, so only the first
render of each structure traces it (~0.2-0.4 s).
`xrimodel.engine.enable_compilation_cache()` also keeps compiled programs on disk
(`~/.cache/xrimodel/jax` by default), so a new process skips compiling scenes of a
structure it has rendered before.

The engine runs on a GPU when JAX has one (install JAX with CUDA support, e.g.
`pip install "jax[cuda13]"`): a 200x200 render of the AGN example takes ~1 s on a laptop
RTX 2060 against ~9 s on its CPU. A larger `System3D(chunk=...)` (rays traced at once)
helps there: 16384 was fastest on that 6 GB card. Rounding differs between devices, so a
few borderline pixels (3 of 40000 there) can be refined on one and not the other.

## Notebooks

`notebooks/` holds executed examples: the format, the sampler and an active star simulated end to
end through XRISALIS (the quickstart), Cyg X-1 around its orbit, AGN tori, cones and jets, an
eclipsing binary star and a binary supermassive black hole (binaries are placed with
`engine.KeplerOrbit`). Each ends with simulated XRISALIS observations (see `notebooks/README.md`).

## Tests

```bash
pytest
```

The statistical tests check counts, energy shifts, broadening, absorption, delays, PSD rms,
transfer functions, and file round trips for every layer type on both grid types.
