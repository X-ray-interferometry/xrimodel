# xrimodel

Spectral-timing source models for X-ray interferometry. Models are built from components,
stored as extended SIMPUT FITS files, and sampled into photon lists (time, position,
energy) for simulators such as [XRISALIS](https://github.com/X-ray-interferometry/XRISALIS).

## Install

```bash
pip install -e ".[dev]"          # format + engine + tests
pip install -e ".[engine]"       # without test tools
pip install xspectrampoline      # optional: XSPEC models and tbabs absorption (GPL-3)
pip install "jax[cuda13]"        # optional: run the engine on an NVIDIA GPU
```

Sampling and file I/O (`xrimodel.format`) need only numpy and astropy; building models with
`xrimodel.engine` needs JAX.

## Quickstart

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
```

![Left: the disc's energy-shift map, blue where its line is shifted down and red where it
is shifted up. Right: light curves of the corona and the disc's line over one
day.](https://x-ray-interferometry.github.io/xrimodel/figures/readme_quickstart.png)

The disc's line is Doppler-shifted across its face (left), and it follows the corona's
light curve with a light-travel delay (right). `examples/quickstart.py` runs this and also
plots the photons' spectrum.

## Documentation

The documentation is at [x-ray-interferometry.github.io/xrimodel](https://x-ray-interferometry.github.io/xrimodel/):

* [Models](https://x-ray-interferometry.github.io/xrimodel/models.html): layers, drivers, grids and photon sampling.
* [Scenes](https://x-ray-interferometry.github.io/xrimodel/scenes.html): 3-D scenes (`System3D`, `XRBinary`), how they are rendered,
  and speed.
* [File format](https://x-ray-interferometry.github.io/xrimodel/format.html): the file format.
* [Examples and tests](https://x-ray-interferometry.github.io/xrimodel/examples.html): example scripts, notebooks and tests.
