# Validation and reproduction

## Software tests

From the repository root, install the package and run the unit and integration suite.

```bash
python -m pip install .
python -m unittest discover -s tests -v
```

## Recorded checks

Machine-readable summaries are in `benchmarks/results/`.

- `stream_stability.json` records three fresh-process repetitions for each batch size on 1,024 POPC frames using CUDA and dynamic masking. Files were pre-read; OS cache residency was unverified. Hardware and storage affect throughput.
- `stream_stages.json` records serialized stage timings. Their sum differs from overlapped end-to-end latency.
- `cache_reads.json` records Windows buffered and cache-bypass read timings. Bypass does not clear device caches.
- `cross_material_dual.json` records block hold-outs on the public APS MgZrCl6 series (https://doi.org/10.6084/m9.figshare.30080968.v1). These tests assess within-series prediction.
- `stress_injection.json` records synthetic stress recovery under isotropic elastic assumptions.

The public-data installation trial and its checksum are described in [REVIEWER_TRIAL.md](REVIEWER_TRIAL.md). Absolute Pd stress lacks an independently measured loading reference.

## Reproduction commands

Replace the placeholder directories with local data locations. The streaming directory must contain `calib.poni`, `mask.edf` and `popc/*.tif`. CUDA is required for the streaming measurements.

```bash
python benchmarks/validate_stream_stability.py --root PATH_TO_STREAM_DATA --output results/stability.json
python benchmarks/measure_stream_stages.py --root PATH_TO_STREAM_DATA --output results/stages.json --stages-only
python benchmarks/measure_cache_reads.py --folder PATH_TO_TIFFS --output results/cache.json
python benchmarks/validate_cross_material_dual.py --data PATH_TO_APS_DATA --output results/cross.json --device cuda
python benchmarks/validate_stress_injection.py --output results/stress.json
```

The cache-bypass measurement requires Windows. Raw data are not redistributed here.
