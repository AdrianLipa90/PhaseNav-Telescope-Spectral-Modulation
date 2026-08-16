# PhaseNav Telescope Spectral Modulation

Private project repository for PhaseNav coded spectral modulation, instrument-aware reconstruction, validation, recurrence decomposition, identifiability, and receiver equivalence analysis.

## Current head

**V7 - Identifiability & Spectral Equivalence Decomposition / modular V5+ architecture**

Canonical package: `phasenav_telescope_v5/`.

The responsibility-oriented package contains:

- `operators/` - information, zeta, Sigma, temporal, plasma, and harmonic operators;
- `modulation/` - unified field, T36 projection, and code metrics;
- `instrument/` - forward model, LSF, temporal response, wavelength jitter, and noise;
- `reconstruction/` - synchronous demodulation, GLS, and covariance utilities;
- `validation/` - controls, frozen threshold calibration, holdout, injection-recovery, detector quality, and metrics;
- `data/` - FITS adapter, NOEMA/T36 projection hook, and validated contracts;
- `provenance/` - evidence packets and SHA-256 manifests;
- `analysis/` - V6 recurrence/equivalence decomposition and V7 identifiability localization;
- `receiver/` - nuisance projection and receiver quotient geometry;
- `benchmarks/` - versioned benchmark entry points.

The legacy `phasenav_telescope/` package remains temporarily for regression compatibility while the modular package becomes the canonical public surface.

Canonical information/intention operator:

```text
kappa = ln(2)/(24*pi) = 0.009193150006360484
```

## V7 measured localization

For the current calibrated instrument model, shifts `+8` and `+53` satisfy the explicit `INSTRUMENT_LAYER_EQUIVALENCE` criterion: weak pre-instrument signed correlations become positive receiver correlations above `0.50` after calibrated instrument propagation. Shifts `+19` and `+56` remain polarity-reversed receiver equivalences.

Machine-readable evidence: `PHASENAV_TELESCOPE_IDENTIFIABILITY_V7.json`.

## Tests

```text
python -m pytest -q
```

Current V7 regression receipt: **48/48 PASS**.

## Monograph

The maintained canonical LaTeX monograph is rooted at `monograph/main.tex` with responsibility-split chapters in `monograph/chapters/`. Chapter 18 contains the V7 identifiability and spectral-equivalence decomposition.

## Architecture

See `ARCHITECTURE.md` for the canonical tree and extension rules.

## Repository rules

See `PROJECT_CONTRACT.md` and `AGENTS.md`. The repository is English-only. Technical artifacts contain implemented mechanisms, equations, measurements, test outcomes, and explicit verification state. Unsolicited interpretation is not added. Any requested interpretation included in repository artifacts must be marked `INTERPRETATION`.
