# 3-D scenes

This page shows how to build a source from parts placed in three dimensions: lamps, opaque
bodies and optically thin gas. `System3D` traces rays through them along the line of sight
and renders the light the observer sees. It assumes you know how scenes, layers and drivers
work ([models.md](models.md)).

3-D scenes need the `engine` extra (JAX).

## A first scene

This scene is a simple active galactic nucleus. A corona lights an opaque torus and a pair
of gas cones, and the observer sees it 50 degrees from the torus's axis:

```python
import xrimodel as xm
from xrimodel.engine import BiCone, Lamp, Scene, System3D, Torus

agn = System3D(name="agn", length_unit="pc", inclination=50.0, node_pa=30.0,
               lamps=[Lamp(name="corona", spectrum={"kind": "powerlaw", "gamma": 1.8,
                                                    "norm": 0.02})],
               bodies=[Torus(name="torus", r_major=0.6, r_minor=0.3)],
               volumes=[BiCone(name="cones", r_in=0.05, r_out=3.0, half_angle=35.0,
                               n0=3e4, index=2.0, absorption="none")])
scene = Scene(ra=182.64, dec=39.41, distance_pc=15e6,
              grid=xm.RegularGrid(nx=200, ny=200, scale=220.0))  # 220 uas pixels
scene.add(agn)
model = scene.render()
print(sorted(layer.name for layer in model.layers))
# ['agn_cones0', 'agn_corona', 'agn_torus']
```

![Sky image of the AGN: the torus's lit inner face near the centre, and two cones of
scattered light extending to opposite corners.](figures/scenes_agn.png)

*The rendered AGN, over six decades of brightness. The torus reflects the corona's light
near the centre, and the cones scatter it out to about 20 mas.*

The corona appears as a point source, `agn_corona`. The torus reflects the corona's light
(`agn_torus`), and the cones scatter it (`agn_cones0`). The cones' light is split by the
column of gas in front of it, so a larger or denser scene gives more `agn_cones<k>`
layers; see [Columns and column bins](#columns-and-column-bins).

`examples/agn.py` adds a clumpy broad-line region and plots the images.

## The frame

A `System3D` places its parts in its own frame, in units of `length_unit`. The frame is then
tilted and turned onto the sky:

| Parameter | Meaning | Units | Default |
| --- | --- | --- | --- |
| `length_unit` | unit of all lengths and positions: `"cm"`, `"km"`, `"Rsun"`, `"AU"`, `"pc"`, `"rg"` (G M / c^2), or a number of cm | | `"cm"` |
| `mass_msun` | mass that sets `"rg"` | solar masses | 1 |
| `inclination` | angle between the frame's z axis and the line of sight | deg | 0 |
| `node_pa` | position angle of the frame's x axis on the sky, East of North | deg | 0 |
| `x`, `y` | sky offset of the frame's origin from the scene's reference position | uas | 0 |
| `nh_ism` | interstellar column in front of the whole system | cm^-2 | 0 |

Velocities are in km/s and gas densities in hydrogen atoms per cm^3 throughout.

## Parts

A scene has three kinds of part: **lamps** that shine, **bodies** that block light, and
**volumes** of gas that scatter and absorb it.

### Lamps

A `Lamp` is a point source of X-rays. It appears in the image, absorbed by whatever lies in
front of it, and it lights every body and volume.

| Parameter | Meaning | Units | Default |
| --- | --- | --- | --- |
| `spectrum` | the lamp's spectrum, as seen from the scene's distance without absorption | spectrum dictionary | required |
| `position` | where the lamp sits | `length_unit` | (0, 0, 0) |
| `velocity` | the lamp's motion, which Doppler-shifts its light | km/s | (0, 0, 0) |
| `driver` | the light curve it follows | | none |
| `illuminates` | whether it lights the other parts | | True |
| `visible` | whether it appears in the image | | True |

### Bodies

A body is opaque. The front-most body along each ray hides everything behind it.

| Body | Shape | Main parameters |
| --- | --- | --- |
| `Sphere` | a sphere, optionally rotating, with emitting spots | `centre`, `radius` |
| `RocheLobe` | a star filling its Roche lobe | `centre`, `companion`, `q` (mass ratio), `r_eq` (volume-equivalent radius) |
| `FlaredDisc` | a disc whose thickness grows outwards, about any axis | `centre`, `axis`, `r_in`, `r_out`, `h_over_r` (at `r_out`) |
| `Torus` | a ring with a circular cross-section | `centre`, `axis`, `r_major`, `r_minor` |
| `CustomBody` | your own shape, from JAX functions | `inside`, `field`, `bound_centre`, `bound_radius` |

Every body can reflect the lamps' light and emit its own:

* `reflection` sets how a lit surface reflects. `"neutral"` uses pexmon templates by
  emission angle, or an approximation of them without XSPEC. `"grey"` reflects the
  incident spectrum unchanged, as from an ionised surface. `None` turns reflection off.
* `albedo` is the fraction of incident photons reflected at normal incidence (default 0.1).
* `emission` makes the surface shine:
  `{"spectrum": ..., "intensity": I0, "spots": [...], "driver": ...}`. `I0` is in
  photon s^-1 cm^-2 sr^-1. A `Sphere` can add spots, each given as
  `{"lat", "lon", "radius", "intensity"}` with angles in degrees.

### Volumes

A volume is optically thin gas. It electron-scatters the lamps' light towards the
observer, absorbs light passing through it, and can emit its own.

| Volume | Gas | Main parameters |
| --- | --- | --- |
| `Shell` | a sphere or shell, with density n0 (r / r_in)^-index | `centre`, `r_in`, `r_out`, `n0`, `index`, `v_r` (radial speed) |
| `BiCone` | one or two cones of gas from an apex | `apex`, `axis`, `half_angle` (deg), `r_in`, `r_out`, `n0`, `index` |
| `GasTorus` | an obscuring torus of gas, smooth or clumpy | `centre`, `axis`, `r_major`, `r_minor`, `n0`, `profile` |
| `BetaWind` | a star's wind, accelerating from `v_base` at the surface towards `v_inf` (a beta law) | `star`, `r_star`, `mdot` (solar masses per year), `v_inf`, `beta`, `focus` |
| `Jet` | a relativistic conical jet, and optionally its counter-jet | `base`, `axis`, `half_angle`, `lorentz`, `knots` |
| `Loop` | a coronal loop on a star's surface | `star`, `r_star`, `foot1`, `foot2`, `height`, `thickness` |
| `CustomVolume` | your own density, from a JAX function | `density`, `bound_centre`, `bound_radius`, `n_ref` |

Every volume shares these options:

| Parameter | Meaning | Default |
| --- | --- | --- |
| `absorption` | how the gas absorbs: `"neutral"`; `"xi"`, which stops absorbing where the ionisation parameter log xi exceeds `log_xi_crit`; or `"none"` | `"neutral"`; `"xi"` for winds; `"none"` for cones, jets and loops |
| `scatter` | strength of electron scattering, 1 for Thomson scattering | 1 (0 for jets and loops) |
| `lines` | emission lines from the scattered light, as `{"e0", "sigma", "yield"}` with energies in keV and `yield` per scattered photon | none |
| `clumping` | puts the gas in clumps, keeping its mean density | none |
| `emission` | the gas's own emissivity, `{"spectrum", "j0", "power", "driver", "illuminates"}` | none |
| `velocity` | bulk motion | (0, 0, 0) km/s |

A volume with `emission` emits j0 (n_H / n_ref)^power photon s^-1 cm^-3 sr^-1. Here n_ref
is the volume's reference density: `n0`, or for a wind its density at twice the star's
radius. `power` is 1 by default, and 2 for a `Loop`. With
`"illuminates": True`, its light also lights the scene, as a few point sources drawn from
its emissivity.

`clumping` is `{"f_vol": 0.1, "size": 0.05, "interclump": 0.0, "seed": 0,
"statistical": False}`:

* `f_vol` is the fraction of the volume that clumps fill;
* `size` is the size of a clump, relative to its distance from the volume's centre;
* `interclump` is the density left between clumps, relative to the smooth density;
* `seed` chooses where the clumps fall;
* `statistical` replaces placed clumps with their average over all placements.

With `"statistical": True`, the gas keeps its mean density for scattering and emission.
Absorption takes the statistics of randomly placed clumps. A path crosses a Poisson number
of clumps, with f_vol per mean chord (2/3 of a clump's size) on average. Light from inside
a clump also crosses part of that clump on its way out.

A statistical render costs about as much as a smooth one, and gives the mean over clump
placements in one render. Placed clumps that are optically thick need many samples per
ray. At the defaults, a test shell of clumps 10-30 absorption depths thick in the
0.5-2 keV band is up to 3 times too bright. Statistical clumps there agree with resolved
placed clumps to ~30%. Surfaces and point lamps keep the mean column through statistical
clumps.

Run `help()` on any part for all of its parameters, for example `help(BetaWind)`.

## An X-ray binary

`XRBinary` builds a binary system from these parts:

* a donor star filling its Roche lobe;
* a flared accretion disc;
* a corona at the compact object, which lights everything else;
* the donor's wind, if `wind=True`.

Its defaults are those of Cyg X-1
([Miller-Jones et al. 2021](https://ui.adsabs.harvard.edu/abs/2021Sci...371.1046M)).

```python
from xrimodel.engine import XRBinary

scene = Scene(ra=299.590315, dec=35.201604, distance_pc=2220.0,
              grid=xm.RegularGrid(nx=320, ny=320, scale=1.0))     # 1 uas pixels
scene.add(XRBinary("cygx1", {"kind": "powerlaw", "gamma": 1.7, "norm": 2.0}, phase=0.5))
model = scene.render()
# layers cygx1_corona, cygx1_star, cygx1_disc, cygx1_wind<k>, cygx1_wind_lines<k>
```

![Sky image of Cyg X-1 at phase 0.5: the corona at the centre, the donor's lit face to the
south-east, and the wind's scattered light around them.](figures/scenes_cygx1.png)

*Cyg X-1 at phase 0.5. The donor's lit face is the bright crescent south-east of the
corona; the wind's scattered light fills the field.*

| Layer | Light |
| --- | --- |
| `<name>_corona` | the corona, a point source |
| `<name>_star` | corona light reflected off the donor's lit face |
| `<name>_disc` | corona light reflected off the disc |
| `<name>_wind<k>` | corona light scattered by the wind, one layer per column bin |
| `<name>_wind_lines<k>` | the wind's Fe XXV and Fe XXVI lines |
| `<name>_disc_bb` | the disc's own thermal emission, if you give a `disc_spectrum` |
| `<name>_adc<k>` | light scattered in an accretion-disc corona, if you give `adc` |

| Parameter | Meaning | Units | Default |
| --- | --- | --- | --- |
| `corona_spectrum` | the corona's spectrum, seen from the scene's distance | spectrum dictionary | required |
| `phase` | orbital phase; 0 is when the compact object is behind the donor | | 0 |
| `m_donor`, `m_compact` | masses | solar masses | 40.6, 21.2 |
| `period_days` | orbital period | days | 5.6 |
| `inclination` | angle between the orbital axis and the line of sight | deg | 27.5 |
| `node_pa` | position angle, East of North, of where the compact object recedes fastest (phase 0.75) | deg | 64 |
| `r_donor` | donor's volume-equivalent radius | solar radii | 22.3 |
| `wind` | whether the donor has a wind; set False for a low-mass X-ray binary | | True |
| `mdot`, `v_inf`, `beta` | wind's mass-loss rate, terminal speed and acceleration | solar masses per year, km/s, dimensionless | 3e-6, 2100, 1.05 |
| `focus_amp` | extra wind density towards the compact object | dimensionless | 0 |
| `clump_f_vol` | fraction of the wind's volume in clumps; None for a smooth wind | dimensionless | None |
| `clump_statistical` | clumps by their statistics, not placed (see `clumping` above) | | False |
| `nh_ism` | interstellar column | cm^-2 | 5.4e21 |

The disc's reflection comes from within about 1 uas of the compact object. For accurate
disc fluxes, use a `QuadtreeGrid` refined towards it (see [models.md](models.md#grids)).
`examples/cygx1.py` renders Cyg X-1 at three orbital phases.

## How a scene is rendered

### Rays per pixel

The renderer first traces one ray per pixel. It then finds the pixels where one ray is not
enough and traces them again with more rays:

| Parameter | Meaning | Default |
| --- | --- | --- |
| `supersample` | rays per pixel side in the first pass | 1 |
| `supersample_max` | rays per pixel side in pixels that need more; None traces every pixel with `supersample` | 4 |
| `refine_tol` | change in an emitter's brightness across a pixel that calls for more rays | 0.05 |
| `refine_dg` | change in an emitter's Doppler factor across a pixel that calls for more rays | 1e-4 |

On the AGN and Cyg X-1 examples, 1-3% of pixels get more rays, and every layer's flux agrees
with tracing 4 x 4 rays in every pixel to 0.1%.

![The AGN's lit pixels in grey, with the pixels traced again in orange: the torus's rim and
inner face, and the cones' inner edges.](figures/refinement.png)

*The pixels of the AGN above that were traced with 4 x 4 rays. They lie where the
brightness changes sharply: the torus's rim and the edges of the cones.*

> [!WARNING]
> Structure that no first-pass ray touches is missed. Use a grid fine enough to resolve
> the smallest features.

### Samples along each ray

Each ray samples the gas between the observer and the front-most body at three sets of
points:

| Parameter | Samples | Default |
| --- | --- | --- |
| `n_coarse` | evenly spaced along the whole ray | 128 |
| `n_angular` | for each lamp, evenly spaced in the angle seen from it, so they crowd where its light is brightest | 48 |
| `n_fine` (on each volume) | clustered towards the volume's dense part | 96 |
| `n_march` | where there is gas, placed after the samples above have found it | None |

![A ray passing a lamp inside a shell of gas and ending on a body, with the three sets of
samples marked along it.](figures/ray_sampling.png)

*One ray through a shell of gas, with fewer samples than the defaults so each can be seen.
The angular samples crowd where the ray passes closest to the lamp. Samples behind the body
are not used.*

The angular samples follow the method of
[Kulla & Fajardo (2012)](https://doi.org/10.1111/j.1467-8659.2012.03148.x).

#### `n_march`

With `n_march` set, the samples above only find where each ray has gas. The renderer then
places `n_march` samples over those stretches, in proportion to the samples that found
gas there, and does the scattering, emission and columns on them. Each stretch is widened
by one sample's segment on either side, so a clump is covered whole.

This pays where most of a ray is empty. With placed clumps (`clump_f_vol=0.1`),
`n_march=128` renders an `XRBinary` 21% faster, and moves no band flux by more than 2%.
In a smooth wind it saves nothing. In a thick absorbing shell, `n_march=256` gives the
0.5-2 keV flux of 2048 samples per ray to 1%. `n_march=64` is 6% too bright there.

### Scattered light

Electron-scattered light follows the Thomson angular law, 3/4 (1 + cos^2 theta), with theta
the angle between the incident and scattered light. A cone of gas therefore looks brighter
face-on than edge-on. Emission lines are isotropic.

![A lamp's ray reaching a point of gas and leaving it towards the observer, with the
scattering angle theta between the two directions.](figures/scattering_geometry.png)

*How each sample of gas adds scattered light. The light is absorbed on both legs of its
path, and arrives later than the lamp's direct light.*

![The Thomson law against scattering angle: 1.5 at 0 and 180 degrees, 0.75 at 90 degrees,
against a flat isotropic line at 1.](figures/thomson_law.png)

*Scattered intensity against angle, relative to isotropic scattering.* A volume that both scatters and emits
lines gives them their own layers, such as `agn_blr_lines<k>`.

> [!WARNING]
> Each photon is scattered at most once. The renderer warns when the electron-scattering
> optical depth along a ray exceeds about 0.3; above that, the scattered flux is less
> accurate.

### Columns and column bins

Light from a scattering or reflecting point is absorbed twice: on its way from the lamp,
and on its way to the observer. The renderer adds both columns to the emitter's maps:

* `NH`, the column of gas that absorbs;
* `NE`, the column of all electrons, which scatter photons out of the line of sight.

Columns from each lamp are looked up in a grid around it, `column_grid`, of
(polar angle, azimuth, log radius) cells (default (48, 96, 128)). The same grid gives the
shadows that bodies cast.

One pixel can see gas behind very different columns. The renderer therefore splits each
volume's light into layers by the column in front of it, in bins half a decade wide
(`nh_bins`, cm^-2, lower edges). A layer's `NH` is the column that gives its light's mean
transmission. The AGN example's soft-band fluxes agree with a render in 61 narrow bins to
about 6%.

![Seven panels of Cyg X-1's wind, one per column bin from 6e21 to 4e23 cm^-2: the lowest
bins hold the diffuse wind around the corona, the highest an arc at the donor
star.](figures/column_bins.png)

*Cyg X-1's wind layers, one per column bin. Light from the dense wind at the donor star is
seen through the most gas, so it is absorbed the most in the soft band.*

### Layers on part of the grid

With `crop=True` (the default), each layer is stored only where it has light: a window of
a regular grid, or the lit cells of a quadtree. A clumpy cloud's layers then take a few
pixels each. `layer.on_grid(scene.grid)` puts a layer back on the full grid, for example
to add maps across layers.

### Motion and delays

Every emitter carries its Doppler factor (`G`) and light-travel delay (`DELAY`) per pixel,
including the lamps' own motion. Reprocessed layers follow their lamp's driver, delayed.

Gas layers also carry each pixel's spread of delays as `delay_bins` equal-flux segments
(default 16; 0 keeps only the mean delay). They are computed the first time
`delay_quantiles` is read, for example by sampling photons, `transfer_function` or
`write_model`. Renders used only for images and spectra skip that work.

## Speed

### Compiled tracers

The first render of a scene compiles its ray tracer, in about 1-2 s. Later renders in the
same Python session reuse it, as long as only parameter values change: phase, inclination,
densities, sizes, masses, distance or spectra. Only the first render of each structure
also traces its program, in about 0.2-0.4 s.

A scene with a different structure compiles again. The structure is:

* which parts the scene has, and their options;
* the grid's `chunk` and the sample counts;
* the exponents `index`, `beta` and `flare`.

To keep compiled programs between sessions, call this once at the start:

```python
from xrimodel.engine import enable_compilation_cache

enable_compilation_cache()      # stores programs in ~/.cache/xrimodel/jax
```

### GPU

The engine runs on an NVIDIA GPU when JAX has CUDA support
(`pip install "jax[cuda13]"`). A 200 x 200 render of the AGN example takes about 1 s on a
laptop RTX 2060, and about 9 s on its CPU.

* `chunk` sets how many rays are traced at once (default 4096). On a GPU, raise it: 16384
  suits a card with 6 GB of memory.
* Rounding differs between devices, so a few borderline pixels may get more rays on one
  device than on another.
