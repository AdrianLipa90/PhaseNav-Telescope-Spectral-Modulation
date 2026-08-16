# PhaseNav Telescope Spectral Modulation

Private project repository for PhaseNav coded spectral modulation, instrument-aware reconstruction, validation, recurrence decomposition, and receiver equivalence analysis.

## Current head

**V6 - Recurrence Decomposition / modular V5+ architecture**

Canonical package: `phasenav_telescope_v5/`.

The responsibility-oriented package contains:

- `operators/` - information, zeta, Sigma, temporal, plasma, and harmonic operators;
- `modulation/` - unified field, T36 projection, and code metrics;
- `instrument/` - forward model, LSF, temporal response, wavelength jitter, and noise;
- `reconstruction/` - synchronous demodulation, GLS, and covariance utilities;
- `validation/` - controls, frozen threshold calibration, holdout, injection-recovery, detector quality, and metrics;
- `data/` - FITS adapter, NOEMA/T36 projection hook, and validated contracts;
- `provenance/` - evidence packets and SHA-256 manifests;
- `analysis/` - V6 recurrence and equivalence-class decomposition;
- `receiver/` - nuisance projection and receiver quotient geometry;
- `benchmarks/` - versioned benchmark entry points.

The legacy `phasenav_telescope/` package remains temporarily for regression compatibility while the modular package becomes the canonical public surface.

Canonical information/intention operator:

```text
kappa = ln(2)/(24*pi) = 0.009193150006360484
```

## Tests

```text
python -m pytest -q
```

Current local receipt after modularization: **42/42 PASS**.

## Monograph

The maintained canonical LaTeX monograph is rooted at `monograph/main.tex` with responsibility-split chapters in `monograph/chapters/`. The synchronized compiled monograph is 45 A4 pages.

## Architecture

See `ARCHITECTURE.md` for the canonical tree and extension rules.

## Repository rules

See `PROJECT_CONTRACT.md` and `AGENTS.md`. The repository is English-only. Technical artifacts contain implemented mechanisms, equations, measurements, test outcomes, and explicit verification state. Unsolicited interpretation is not added. Any requested interpretation included in repository artifacts must be marked `INTERPRETATION`.
