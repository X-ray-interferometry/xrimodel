# Roadmap

## Features in 0.1

* **Format**:
  * separable, SpecMap, SpecCube and photon layers;
  * regular and quadtree grids;
  * light-curve and PSD drivers;
  * MODELSPEC;
  * reads plain SIMPUT 1.1.
* **Sampler**: exact Poisson thinning with per-pixel delays, G shifts, broadening and
  absorption.
* **Engine**: `Scene`, `PointSource`, `GaussianBlob` and `ThinDisc`. `ThinDisc` has:
  * Newtonian Keplerian orbits;
  * special-relativistic Doppler;
  * an optional sqrt(1 - 2/r) redshift;
  * lamp-post delays.
* **Adapters**:
  * XSPEC spectra and tbabs cross-sections via xspectrampoline;
  * `transfer_function` for nDspec.

## Features in 0.2

* **`engine.raytrace`**: line-of-sight ray marching helpers:
  * implicit-solid hits refined by bisection inside bounding spheres;
  * shadow tests;
  * normals from field gradients;
  * Doppler factors.
* **`engine.XRBinary`**:
  * parts: a Roche donor, a flared disc (H/R ~ r^(1/8), tapered to zero at r_in), corona
    and disc-blackbody point sources, and a beta-law wind with an ionisation threshold
    and the donor's shadow;
  * depth compositing, and wind absorption (the wind split into column bins);
  * reflection normalised from the corona (pexmon templates by emission angle, with an
    approximate fallback);
  * electron-scattering Doppler shifts and light-travel delays;
  * a Cyg X-1 example;
  * tests: Kepler separation, Roche radius, orbital Doppler, dips at superior
    conjunction, disc shadow, sky rotation sense, convergence on adaptive grids.
* **`engine.System3D`**: general scenes.
  * Parts:
    * lamps;
    * bodies: Sphere, RocheLobe, FlaredDisc, Torus, custom;
    * volumes: BetaWind, Shell, BiCone, Jet, Loop, custom.
  * Several illuminators, including extended ones (emitting volumes discretised into
    point illuminators).
  * Per-illuminator column and shadow grids, so the illuminating light is absorbed and
    shadowed.
  * Focused and clumped winds.
  * Lamp motion in all Doppler factors.
  * `GasTorus`: an absorbing, scattering, optionally clumpy torus.
  * A SpecMap electron-column plane `NE` (Klein-Nishina losses, for Compton-thick and
    ionised columns).
  * XRBinary is now a preset.
  * `examples/agn.py`.
  * Tests against closed forms: thin-sphere scattering fraction tau, incident column on
    limb rays, jet/counter-jet ratio, spot and loop fluxes, sphere reflection and the
    moving-mirror shift, clump mass conservation, ModelSpec round trip.
* **`engine.KeplerOrbit`**:
  * two-body positions and velocities (any eccentricity) to place binaries in a
    System3D;
  * notebooks 04 (Algol-like eclipsing binary) and 05 (binary SMBH).
* **XRISALIS integration** (in XRISALIS `main`):
  * `XrimodelSource` samples xrimodel models and folds the photons through the ARF;
  * attitude is interpolated per photon;
  * sky positions are projected from the tangent plane at the nominal pointing.
* **Rendering**:
  * adaptive supersampling;
  * the Thomson phase function;
  * per-pixel delay distributions (computed when first read);
  * column bins by mean transmission;
  * layers cropped to their light;
  * equi-angular samples about each illuminator;
  * compiled tracers reused across parameter changes;
  * GPU support.
## Next

1. **Per-epoch layers** for geometric time evolution (orbits, eclipses, precession). A
   `System3D` renders one epoch, so an orbit is now several separate models
   (`XRBinary(phase=...)`, `KeplerOrbit`); per-epoch layers would let one model hold them
   all, interpolated by the sampler. In the file, a `LIGHTCURVE` table would have one row
   per epoch or phase, each pointing to that epoch's layers.
2. **Binaries over the orbit**: `XRBinary` and `KeplerOrbit` scenes written as per-epoch
   layers (ephemeris, eclipses, phase-dependent Doppler, absorption and irradiation
   delays). Needs 1.
3. **Scattering**:
   * clump shadows as a statistical average: the mean transmission through clumped gas
     between an illuminator and the gas it lights;
   * an approximate multiple-scattering correction for gas whose electron-scattering depth
     exceeds ~0.3, where the renderer now only warns.
4. **Black hole disc**: kerrz and Gradus.jl producers of `G`/`DELAY` maps, angle-dependent
   reflection templates (`TIDX`), checked against each other and against relline.
   `ThinDisc` is Newtonian with special-relativistic Doppler until then.
5. **GUI** (Panel) on `Scene.to_spec` / `from_spec`.
6. **Fitting**: JAX gradients through the engine. The ray tracer is JAX, but turning its
   output into layers is numpy, so gradients do not reach the model yet.
7. **More engine components**:
   * image/cube import as engine components;
   * time-dependent clumps;
   * extended illuminators that are bodies (surface emission);
   * beamed (non-isotropic) illuminators.
