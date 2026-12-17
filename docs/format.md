# xrimodel file format 0.1 (extended SIMPUT)

This page specifies the file that `xm.write_model` writes and `xm.read_model` reads. It is
for people writing their own readers or writers. To build and sample models in Python, see
[models.md](models.md) instead.

## Overview

An xrimodel file is a valid
[SIMPUT 1.1](https://hea-www.harvard.edu/heasarc/formats/simput-1.1.0.pdf) FITS file. Each
layer of a model is one row of the source catalogue, `SRC_CAT`.

Some layers hold more than SIMPUT can express, such as a different spectrum in every pixel.
For these, the standard columns hold an approximation that is a product of one spectrum and
one image. SIMPUT-only tools, such as SIXTE, read that approximation and still get the
right total flux, spectrum and band image. The exact layer is stored in an extension named
in the extra column `LAYER`, which those tools ignore.

## Conventions

| Quantity | Unit or convention |
| --- | --- |
| Sky offsets | uas, on the tangent plane at `REFRA`, `REFDEC` (primary header); x East, y North |
| Energies | keV |
| Times | s since `MJDREF` (TT); `TIMEZERO = 0` |
| Flux density | photon s^-1 cm^-2 keV^-1 |
| Flux of a pixel (`NORM`) | photon s^-1 cm^-2, integrated over the pixel and averaged over time |

A float64 right ascension in degrees resolves only about 0.2 uas. Photon lists and point
sources therefore also store their offsets, `X_OFF` and `Y_OFF` in uas, and readers should
use those.

## Primary header

| Keyword | Meaning |
| --- | --- |
| `XRIFMT` | version of this format |
| `XRIMODEL` | version of xrimodel that wrote the file |
| `REFRA`, `REFDEC` | reference position, the tangent point of the sky offsets (deg) |
| `MJDREF` | time origin (MJD, TT) |

## SRC_CAT

`SRC_CAT` has the standard SIMPUT columns, plus these:

| Column | Meaning |
| --- | --- |
| `LAYTYPE` | the layer's type: `separable`, `specmap`, `speccube` or `photons` |
| `LAYER` | EXTNAME of the extension that holds the exact layer; empty for plain separable layers |
| `X_OFF`, `Y_OFF` | offset of a point source or of the layer's centroid (uas) |

The standard columns are filled as follows:

* `FLUX` equals the energy flux of the row's `SPECTRUM` between `E_MIN` and `E_MAX`, so
  SIMPUT's renormalisation changes nothing.
* For `specmap` and `speccube` rows, `SPECTRUM` is the observed spectrum summed over pixels,
  and `IMAGE` is the band image.
* On an adaptive grid, `IMAGE` is `NULL`, and `RA`, `DEC` give the flux centroid.
* `TIMING` points at the layer's driver.

## SPECTRUM

Each row of `SPECTRUM` is one spectrum:

| Column | Meaning | Units |
| --- | --- | --- |
| `NAME` | the spectrum's name | |
| `ENERGY` | bin centres | keV |
| `FLUXDENSITY` | flux density in each bin | photon s^-1 cm^-2 keV^-1 |
| `E_EDGES` | the n+1 bin edges | keV |

With `E_EDGES`, the spectrum is constant within each bin. The templates of a SpecMap layer
are rows named `<layer>:T<k>`, each normalised to a photon flux of 1.

## Drivers (TIMING)

A driver is a light curve that scales the flux of the layers that point to it. Each driver
extension carries its name in `DRVNAME`, and several layers can share one driver.

### `LC_<name>`: a tabulated light curve

A SIMPUT `LIGHTCURVE` extension:

* columns `TIME` (s) or `PHASE`, and `FLUX`, with a mean of about 1;
* keywords `PERIODIC`, `PERIOD` (s), `PHASE0`, and `DPERIOD`, the period's derivatives.

The flux is linearly interpolated between rows.

### `PSD_<name>`: a light curve from a power spectrum

A SIMPUT `POWSPEC` extension, with columns `FREQUENCY` (Hz) and `POWER`
(fractional rms^2 Hz^-1), and these keywords:

| Keyword | Meaning | Default |
| --- | --- | --- |
| `SEED` | random seed of the realisation | 0 |
| `XFORM` | `exponential`, which makes the flux log-normal, or `linear` | `exponential` |
| `DT` | time step of the realisation (s) | 1 / (8 f_max) |
| `SPANSTRT`, `SPANSTOP` | a fixed interval for the realisation (s) | none |

A reader realises the light curve when it samples photons, with the method of
[Timmer & Koenig (1995)](https://ui.adsabs.harvard.edu/abs/1995A%26A...300..707T).

* **With a span**, the realisation covers exactly that interval. Every sampling window
  inside it then sees the same light curve.
* **Without a span**, each sampling call realises the driver once, over all the time its
  layers need.

All layers that share a driver must see one realisation, so that delayed layers stay
coherent with it.

## SPECMAP (`SMAP_<layer>`)

A SpecMap layer stores rest-frame spectral templates, plus maps that say how each pixel
uses them:

| Plane | Meaning | Units | Default |
| --- | --- | --- | --- |
| `NORM` | photon flux of the pixel, before absorption | photon s^-1 cm^-2 | required |
| `G` | energy shift: E_obs = `G` E_rest, from Doppler and gravitational shifts | dimensionless | 1 |
| `DELAY` | light-travel delay after the driver | s | 0 |
| `SIGMA` | fractional Gaussian broadening, from unresolved motion within the pixel | dimensionless | 0 |
| `NH` | column of absorbing gas along the line of sight | cm^-2 | 0 |
| `TIDX` | which template the pixel uses (0-based) | | 0 |
| `NE` | column of all electrons along the line of sight, which scatter photons out of the beam (Klein-Nishina) | cm^-2 | 0 |

`NH` counts only gas that absorbs: neutral or weakly ionised gas. `NE` counts all electrons
in front of the pixel, so Compton-thick and ionised columns also lose photons to
scattering. Files without an `NE` plane are read with `NE` = 0.

How the maps are stored depends on the grid:

* **Regular grid**: a 3-D image (plane, y, x), with a TAN WCS on axes 1 and 2 and
  `PLANEn` keywords naming the planes.
* **Adaptive grid**: a BINTABLE with a `NUNIQ` column for the cells and one column per
  plane.

The header also holds `NTEMPL`, the number of templates; `TEMPLk`, their names; and
`ABSMODEL`, the absorption cross-section (`powerlaw-approx` or `tbabs`).

Each layer has its own grid. Layers of one scene may cover different windows of the same
pixels, or different cells of the same quadtree, each only where it has light.

### Delay distributions (`SDLY_<layer>`)

A pixel's light can arrive with a spread of delays. A SpecMap layer can store that spread
in an optional extension, named by the SPECMAP header keyword `DELAYQ`.

The extension holds, for each pixel, the delays by which k/K of its flux has arrived, for
k = 0, ..., K. `NSEGMENT` gives K. The flux is spread evenly in delay between neighbouring
values, so the pixel's light falls into K segments of equal flux. Values are stored minus
`DELAY`.

* **Regular grid**: a float32 image (K+1, y, x), tile-compressed without loss (GZIP_2,
  not quantised).
* **Adaptive grid**: a BINTABLE with a vector column `DELAYQ`, in the order of the SPECMAP
  rows.

Without this extension, all of a pixel's light has the single delay `DELAY`. With it,
`DELAY` is the flux-weighted mean delay, and sampling uses the distribution.

### Sampling a SpecMap layer

A photon from pixel p is drawn as follows:

1. Its arrival time t follows the rate `NORM`_p x area x D(t - `DELAY`_p), where D is the
   driver's light curve. With a delay distribution, D is averaged over the pixel's delays.
2. Its rest-frame energy E_rest is drawn from template `TIDX`_p.
3. Its observed energy is E = `G`_p E_rest (1 + `SIGMA`_p N(0, 1)), with N(0, 1) a
   standard normal deviate.
4. It is kept with probability exp(-`NH`_p sigma(E) - `NE`_p sigma_KN(E)). Here sigma(E)
   is the absorption cross-section per hydrogen atom, and sigma_KN(E) the Klein-Nishina
   cross-section per electron.

## SPECCUBE (`SCUBE_<layer>` and `SCEB_<layer>`)

A SpecCube layer stores the flux density of every pixel in every energy bin.

* **Regular grid**: a tile-compressed (GZIP_2) int16 image (E, y, x), quantised in log
  flux. A stored value q stands for 10^(`LOGZERO` + (q + 32767) `LOGSTEP`), and q =
  `QZERO` (-32768) stands for 0. This covers ten decades below the maximum, with a relative
  error below 2e-4.
* **Adaptive grid**: a BINTABLE with columns `NUNIQ` and a vector `FLUX`.

The energy bins are in `SCEB_<layer>`, as columns `E_MIN` and `E_MAX` (keV).

## PHOTONS (`PHL_<layer>`)

A photon layer is a SIMPUT `PHOTONS` extension, with columns `TIME`, `RA`, `DEC` and
`ENERGY`, plus `X_OFF` and `Y_OFF` (uas). Its header gives:

| Keyword | Meaning |
| --- | --- |
| `AREA` | collecting area the photons were drawn for (cm^2) |
| `TSTART`, `TSTOP` | time interval the photons cover (s) |

Sampling a photon layer for a smaller area thins the list at random. Sampling it for a
larger area is an error.

## Adaptive grids (QTGRID)

An adaptive grid is a quadtree: a square root cell, split recursively into four. Tables on
an adaptive grid carry these header keywords:

| Keyword | Meaning |
| --- | --- |
| `GRIDTYPE` | `'QUADTREE'` |
| `HDUCLAS2` | `'QTGRID'` |
| `QTROOT` | side of the root cell (uas) |
| `GRIDX0`, `GRIDY0` | centre of the root cell (uas) |

Each cell has the id `NUNIQ` = 4 x 4^level + morton(ix, iy), where ix counts East, iy
counts North, and the cell's side is `QTROOT` / 2^level. Separable layers on an adaptive
grid store their image in a `QIMG_<layer>` table, with columns `NUNIQ` and `WEIGHT`.

## MODELSPEC

`MODELSPEC` is a uint8 image holding, as UTF-8 JSON, the description of the scene that
produced the file. `xrimodel.engine.Scene.from_spec` rebuilds the scene from it.

## Not yet in 0.1

Layers that change with geometry over time, such as an orbit or an eclipse, are not yet
part of the format. They are planned as a `LIGHTCURVE` whose rows each point to the set of
layers for one epoch or phase, interpolated by the sampler.
