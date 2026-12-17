# Examples and tests

The repository holds example scripts, executed notebooks and a statistical test suite.

## Examples and notebooks

* [`examples/`](https://github.com/X-ray-interferometry/xrimodel/tree/main/examples):
  scripts for the quickstart, an AGN and Cyg X-1.
* [`notebooks/`](https://github.com/X-ray-interferometry/xrimodel/tree/main/notebooks):
  executed examples. These cover the format, the sampler, Cyg X-1 around its orbit, AGN
  tori, cones and jets, an eclipsing binary star and a binary supermassive black hole. Each
  ends with simulated XRISALIS observations.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The statistical tests check counts, energy shifts, broadening, absorption, delays, PSD rms,
transfer functions, and file round trips for every layer type on both grid types.
