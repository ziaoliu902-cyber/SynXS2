# SynXS 2.1

SynXS is a Python platform for synchrotron SAXS/WAXS reduction and analysis. It provides streaming integration with dynamic masks, hardware-adaptive execution, provenance tracking, and tools for profile fitting and phase unmixing.

## Install

Use Python 3.10 or later.

```bash
python -m pip install .
python -m synxs2.cli --help
python -m unittest discover -s tests -v
```

For CUDA, install a PyTorch build compatible with your driver. Optional acceleration dependencies can be installed with `python -m pip install '.[accel]'`.

## Try with public data

The installation trial downloads a publicly deposited APS diffraction series, verifies its SHA-256 checksum, and fits eight frames on CPU.

```bash
python benchmarks/reviewer_trial.py --input data/aps.csv --download --output trial_result.json
```

The source dataset is available at https://doi.org/10.6084/m9.figshare.30080968.v1 and remains subject to its source terms. The trial reports in-sample reconstruction.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [CLI and API reference](docs/API_REFERENCE.md)
- [Public-data trial](docs/REVIEWER_TRIAL.md)
- [Validation and reproduction](docs/VALIDATION.md)

The benchmark scripts include examples that require external data or specific hardware. Raw detector data are not bundled. Some historical benchmark scripts contain local default paths that need adapting.

## License

MIT. See [LICENSE](LICENSE).
