# Reviewer trial

Install the source archive with Python 3.10 or later using `python -m pip install .`.
From the extracted source directory, run:

```
python benchmarks/reviewer_trial.py --input data/aps.csv --download --output trial_result.json
```

The command downloads the public APS diffraction CSV from Figshare, checks its SHA-256,
and fits eight frames on CPU. An existing copy can be supplied with `--input` without
`--download`. Network access is needed for the download. The result is an in-sample
fit and serves as an installation trial. The full validation protocol is in
VALIDATION_2026-12-26.md. The data remain at the source and are subject to its terms.

Source: Rom et al., Figure 3: In situ SPXRD, Figshare,
https://doi.org/10.6084/m9.figshare.30080968.v1
