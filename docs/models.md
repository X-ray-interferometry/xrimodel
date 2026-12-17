# Models and sampling

This page shows how to build a source model, save it to a file and draw photons from it.
It covers the sky-plane components and the parts of a model that every source shares; for
3-D scenes, see [scenes.md](scenes.md).

Building models needs the `engine` extra (JAX). Reading files and sampling photons need
only numpy and astropy (`xrimodel.format`).

## What a model is

A model is a list of **layers** on the sky, placed relative to a reference position. Each
layer holds part of the source's emission: an image with a spectrum, a map of spectra, or
a list of photons. A layer can follow a **driver**, a named light curve that scales its
flux in time.

| Field of `xm.Model` | Meaning | Units |
| --- | --- | --- |
| `ra`, `dec` | reference position (the tangent point of the sky offsets) | deg |
| `layers` | the emission, as a list of layers | |
| `drivers` | light curves by name, which layers refer to | |
| `mjdref` | the time origin | MJD (TT) |

Positions within a model are offsets from the reference position, in micro-arcseconds
(uas), with x pointing East and y North.

## Building a model from components

A `Scene` collects components and renders them into a model. You give it the reference
position, the source's distance and the pixel grid to render on:

```python
import numpy as np
import xrimodel as xm
from xrimodel.engine import GaussianBlob, PointSource, Scene

scene = Scene(ra=150.0, dec=2.0, distance_pc=1e6,
              grid=xm.RegularGrid(nx=256, ny=256, scale=0.5))    # 0.5 uas pixels
scene.add(PointSource("core", {"kind": "powerlaw", "gamma": 2.0, "norm": 1e-3}))
scene.add(GaussianBlob("halo", {"kind": "powerlaw", "gamma": 2.5, "norm": 2e-4},
                       sigma=10.0, x=20.0))                       # 10 uas wide, 20 uas East
model = scene.render()
print([layer.name for layer in model.layers])                    # ['core', 'halo']
```

Each component becomes one or more layers named after it.

![Sky image of the page's final model: the Gaussian halo, the disc around the core, and
the core and flare as point sources.](figures/models_sky.png)

*The photon flux of the model built on this page, after the flare and disc are added
below. Point sources are marked with circles.*

| Component | Emission | Main parameters |
| --- | --- | --- |
| `PointSource` | an unresolved source | `spectrum`; `x`, `y` (uas) |
| `GaussianBlob` | a circular Gaussian of surface brightness | `spectrum`; `sigma`, `x`, `y` (uas) |
| `ThinDisc` | a thin Keplerian disc, emitting a line or continuum | `template`, `flux` (photon s^-1 cm^-2), `mass_msun`, `r_in` and `r_out` (gravitational radii), `inclination` (deg) |

`ThinDisc` works in flat space, with special-relativistic Doppler shifts. Its option
`gravitational_redshift` adds the redshift factor sqrt(1 - 2 r_g / r), but not light
bending.

### Spectra

Components take their spectrum as a dictionary, so that a scene can be saved and rebuilt.
The key `kind` selects the shape:

| `kind` | Parameters | Units |
| --- | --- | --- |
| `powerlaw` | `gamma`; `norm` at 1 keV | photon s^-1 cm^-2 keV^-1 |
| `cutoffpl` | `gamma`, `e_cut` (keV); `norm` at 1 keV | photon s^-1 cm^-2 keV^-1 |
| `diskbb` | `t_in` (keV); `norm` as in XSPEC's `diskbb` | |
| `blackbody` | `kt` (keV); `norm`, the value of the peak bin | photon s^-1 cm^-2 keV^-1 |
| `gaussian_line` | `e0`, `sigma` (keV); `flux` | photon s^-1 cm^-2 |
| `xspec` | `model` (an XSPEC model name), `params`, `norm` | as in XSPEC |
| `sum` | `parts`, a list of spectrum dictionaries | |

The `xspec` kind needs [xspectrampoline](https://pypi.org/project/xspectrampoline/), which
runs XSPEC's model library without HEASoft. Spectra are evaluated on the scene's energy
grid, `scene.energy_edges` (default 0.3-12 keV in 50 eV bins).

## Layer types

Components render into four kinds of layer. You can also build layers directly, for
example from another code's output.

| Layer | Holds | Use for |
| --- | --- | --- |
| `SeparableLayer` | one spectrum, and an image of relative weights (none for a point source) | point sources and simple extended sources; this is plain SIMPUT |
| `SpecMapLayer` | rest-frame spectral templates, and per-pixel maps that shift, broaden, delay and absorb them | discs, winds and binaries |
| `SpecCubeLayer` | the flux in every pixel and energy bin | the output of external simulations |
| `PhotonLayer` | a list of photons | Monte Carlo codes and real data |

A `SpecMapLayer` stores its maps in `layer.maps`, by plane name:

| Plane | Meaning | Units | Default |
| --- | --- | --- | --- |
| `NORM` | photon flux of the pixel, before absorption | photon s^-1 cm^-2 | required |
| `G` | energy shift: observed energy = `G` x rest-frame energy | dimensionless | 1 |
| `DELAY` | light-travel delay after the layer's driver | s | 0 |
| `SIGMA` | fractional Gaussian broadening, from unresolved motion within the pixel | dimensionless | 0 |
| `NH` | column of absorbing gas in front of the pixel | cm^-2 | 0 |
| `NE` | column of all electrons in front of the pixel, which scatter photons out of the line of sight | cm^-2 | 0 |
| `TIDX` | which template the pixel uses (0-based) | | 0 |

[format.md](format.md) gives the exact definitions.

## Making the emission vary

A driver is a light curve, normalised to a mean of about 1, that scales the flux of every
layer that names it. Add the driver to the scene, then name it in the components:

```python
f = np.geomspace(1e-5, 1e-2, 300)                                # Hz
scene.add_driver(xm.PSDDriver(f, xm.broken_powerlaw_psd(f, rms=0.5, f_break=1e-4),
                              name="flicker", seed=1))
scene.add(PointSource("flare", {"kind": "powerlaw", "gamma": 1.8, "norm": 5e-4},
                      x=-15.0, driver="flicker"))
model = scene.render()
```

![Light curves of the core and flare photons over one day: the core stays near 280
photons per ks, while the flare varies between about 50 and 340.](figures/models_lightcurves.png)

*Photons sampled from this model over one day, in 30-minute bins. The core has no driver,
so only Poisson noise moves it. The flare follows `flicker`.*

There are three kinds of driver:

| Driver | Light curve | Main parameters |
| --- | --- | --- |
| `Constant` | a constant flux | `name` |
| `LightCurve` | a table, linearly interpolated, in time or in periodic phase | `x` (s, or phase), `flux`; `periodic`, `period` (s) |
| `PSDDriver` | a random light curve with a given power spectrum | `frequency` (Hz), `power` (fractional rms^2 Hz^-1), `seed` |

A `PSDDriver` is realised when photons are sampled, using the method of
[Timmer & Koenig (1995)](https://ui.adsabs.harvard.edu/abs/1995A%26A...300..707T). All
layers that share a driver see the same realisation, so a layer that reprocesses another's
light follows it.

## Delays

A `SpecMapLayer` follows its driver late by its `DELAY` map: the light-travel time from the
driver's source to the pixel and on to the observer. A disc lit by a corona, for example,
follows the corona's light curve, delayed by the distance its light travels.

Light from one pixel can also arrive with a spread of delays, such as from the near and
far sides of a shell. A layer can then carry the whole distribution in `delay_quantiles`,
an array of shape (pixels, K+1). Row p holds the delays by which 0, 1/K, ..., 1 of pixel
p's flux has arrived. 3-D scenes fill it for gas.

The energy-delay transfer function of a layer is the photon flux arriving in each energy
bin with each delay. Spectral-timing codes such as [nDspec](https://ndspec.readthedocs.io)
turn it into lags and cross spectra. This disc reprocesses the `flicker` driver's light
into an iron line:

```python
from xrimodel.engine import ThinDisc

scene.add(ThinDisc("disc", {"kind": "gaussian_line", "e0": 6.4, "sigma": 0.003}, flux=1e-4,
                   mass_msun=1e8, r_out=30, inclination=40, driver="flicker"))
model = scene.render()
disc = next(layer for layer in model.layers if layer.name == "disc")
psi = xm.transfer_function(disc, np.linspace(4.5, 7.5, 61),     # energy edges, keV
                           np.linspace(0.0, 30000.0, 31))        # delay edges, s
print(psi.shape)                                                 # (60, 30)
```

`psi` is in photon s^-1 cm^-2 per bin.

![The disc's transfer function: flux by energy and delay, starting at about 8 ks and
spreading over 4.6-7.5 keV.](figures/models_transfer.png)

*The disc's transfer function. Light from the near side arrives first. The red and blue
wings come from the sides of the disc that move towards and away from the observer.*

## Grids

The scene's grid sets where layers are rendered.

* `RegularGrid(nx, ny, scale)` is a grid of square pixels, `scale` uas on a side.
* `QuadtreeGrid` is an adaptive grid. It splits cells only where you ask, so that small
  structure can be resolved without a large regular grid.

`QuadtreeGrid.refine` builds one from a function that decides which cells to split. This
grid is 200 uas across and splits cells down to 0.2 uas near the centre:

```python
grid = xm.QuadtreeGrid.refine(
    root_size=200.0, max_level=10, min_level=4,
    refine_fn=lambda x, y, size: np.hypot(x, y) < 5 * size)     # finer near (0, 0)
```

![The quadtree's cells: large cells at the edges, splitting down to the smallest near the
centre.](figures/models_quadtree.png)

*The cells of this quadtree. They split down to 0.2 uas near the centre.*

Each layer has its own grid. A layer may cover only the part of the scene's grid where it
has light; `layer.on_grid(scene.grid)` puts it back on the full grid.

## Writing and reading files

Models are saved as extended SIMPUT FITS files. SIMPUT-only tools, such as SIXTE, can read
them too: they get each layer's total flux, spectrum and band image.

```python
xm.write_model(model, "model.fits", overwrite=True)
model = xm.read_model("model.fits")
```

`read_model` also reads plain SIMPUT 1.1 files, as separable and photon layers.

## Sampling photons

`sample_photons` draws the photons that a collecting area receives in a time interval:

```python
photons = xm.sample_photons(model, 0.0, 86400.0, area=100.0, rng=1)   # 1 day on 100 cm^2
print(len(photons.time))
```

| Field of `Photons` | Meaning | Units |
| --- | --- | --- |
| `time` | arrival time, since `model.mjdref` | s |
| `x`, `y` | sky offset from the reference position (East, North) | uas |
| `energy` | photon energy | keV |
| `layer` | index of the photon's layer in `layer_names` | |

* Photons come in no particular order. Pass `sort=True` to order them by arrival time,
  at the cost of sorting the whole list.
* `area` can be an `xm.EffectiveArea`, an area that depends on energy, such as an ARF.
  Then only the photons that the area collects are drawn.

```python
edges = np.linspace(0.3, 12.0, 118)                              # keV
arf = xm.EffectiveArea(edges, 100.0 * np.exp(-edges[:-1] / 6.0))  # cm^2
photons = xm.sample_photons(model, 0.0, 86400.0, area=arf, rng=1)
```

[XRISALIS](https://github.com/X-ray-interferometry/XRISALIS) reads xrimodel files as
`xrisalis.sources.XrimodelSource`. It samples them with xrimodel and folds the photons
through its own ARF. `notebooks/01_quickstart.ipynb` shows the whole pipeline.
