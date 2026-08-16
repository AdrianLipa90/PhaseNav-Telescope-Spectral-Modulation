# PhaseNav Telescope Spectral Modulation

Private project repository for PhaseNav coded spectral modulation, instrument-aware reconstruction, validation, recurrence decomposition, identifiability, receiver equivalence analysis, and half-duality feasibility testing.

## Current head

**V8-A - Half-Duality Pair-Geometry Feasibility / modular V5+ architecture**

Canonical package: `phasenav_telescope_v5/`.

The responsibility-oriented package contains:

- `operators/` - information, zeta, Sigma, temporal, plasma, and harmonic operators;
- `modulation/` - unified field, T36 projection, and code metrics;
- `instrument/` - forward model, LSF, temporal response, wavelength jitter, and noise;
- `reconstruction/` - synchronous demodulation, GLS, and covariance utilities;
- `validation/` - controls, frozen threshold calibration, holdout, injection-recovery, detector quality, and metrics;
- `data/` - FITS adapter, NOEMA/T36 projection hook, and validated contracts;
- `provenance/` - evidence packets and SHA-256 manifests;
- `analysis/` - V6 recurrence/equivalence decomposition, V7 identifiability localization, V8-A half-duality feasibility, and exact cyclic shift arithmetic;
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

## V8-A frozen pair-geometry probe

V8-A introduces an independent falsification-first probe based on the 18-pair interleaved geometry used by the Secret-of-a-Half PhaseNav construction. The telescope generator is unchanged and no canonical identification between telescope T36 and the Secret-of-a-Half theta state is asserted.

Frozen pairing:

```text
(0,1), (2,3), ..., (34,35)
```

Across all eight supported source labels, the frozen interleaved pairing produced a lower radial pair defect than the shifted nearest-neighbour control. Random-perfect-matching z-scores ranged from approximately `-2.99` to `-4.11` in the frozen 512-matching null bank. Status: `CANDIDATE_NOT_PROMOTED`.

Machine-readable evidence: `PHASENAV_TELESCOPE_HALF_DUALITY_FEASIBILITY_V8A.json`.

### Exact cyclic audit of V7 shifts

V8-A also records an exact arithmetic audit of the previously observed shifts `{8,19,53,56}` in `Z/64Z`. The audit records `56 = -8 (mod 64)`, `53 = 8 - 19 (mod 64)`, `v2(8)=v2(56)=3`, and the primality of `19` and `53`. Status: `EXACT_ARITHMETIC_ONLY`; no causal, physical, spectral, or prime-generation mechanism is asserted.

Machine-readable evidence: `PHASENAV_TELESCOPE_SHIFT_ARITHMETIC_AUDIT_V8A.json`.

## Tests

```text
python -m pytest -q
```

Current V8-A regression receipt: **58/58 PASS**.

## Monograph

The maintained canonical LaTeX monograph is rooted at `monograph/main.tex` with responsibility-split chapters in `monograph/chapters/`. Chapter 18 contains the V7 identifiability decomposition and Chapter `18b` records the V8-A half-duality feasibility gate and exact cyclic shift audit.

## Architecture

See `ARCHITECTURE.md` for the canonical tree and extension rules.

## Repository rules

See `PROJECT_CONTRACT.md` and `AGENTS.md`. The repository is English-only. Technical artifacts contain implemented mechanisms, equations, measurements, test outcomes, and explicit verification state. Unsolicited interpretation is not added. Any requested interpretation included in repository artifacts must be marked `INTERPRETATION`.
