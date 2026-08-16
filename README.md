# PhaseNav Telescope Spectral Modulation

Private project repository for PhaseNav coded spectral modulation, instrument-aware reconstruction, validation, recurrence decomposition, identifiability, receiver equivalence analysis, half-duality feasibility, exact cyclic arithmetic, and typed vector geometry.

## Current head

**PhaseNav Vector Schema V2 / V8-A modular architecture**

Canonical package: `phasenav_telescope_v5/`.

The responsibility-oriented package contains:

- `operators/` - information, zeta, Sigma, temporal, plasma, and harmonic operators;
- `modulation/` - unified field, T36 projection, and code metrics;
- `instrument/` - forward model, LSF, temporal response, wavelength jitter, and noise;
- `reconstruction/` - synchronous demodulation, GLS, and covariance utilities;
- `validation/` - controls, frozen threshold calibration, holdout, injection-recovery, detector quality, and metrics;
- `data/` - FITS adapter, NOEMA/T36 projection hook, and validated contracts;
- `provenance/` - evidence packets and SHA-256 manifests;
- `analysis/` - V6 recurrence/equivalence decomposition, V7 identifiability localization, V8-A half-duality feasibility, exact cyclic arithmetic, and PhaseNav Vector Schema V2;
- `receiver/` - nuisance projection and receiver quotient geometry;
- `benchmarks/` - versioned benchmark entry points.

The legacy `phasenav_telescope/` package remains temporarily for regression compatibility while the modular package is the canonical public surface.

Canonical information/intention operator:

```text
kappa = ln(2)/(24*pi) = 0.009193150006360484
```

## PhaseNav Vector Schema V2

Vector Schema V2 preserves the canonical 36-dimensional phase core and adds typed relational subspaces instead of increasing the flat vector dimension arbitrarily.

```text
core_phase_36                 36 angle coordinates
pair_log_gain_ratio_18        18 real pair coordinates
involution_symmetric_18       18 complex +1 swap eigenmodes
involution_antisymmetric_18   18 complex -1 swap eigenmodes
recurrence_identifiability_11 11 measured/derived metrics
cyclic_arithmetic_7            7 exact arithmetic coordinates
instrument_transform_6         6 measured/derived transition metrics
```

Architecture:

```text
36D_CORE_PLUS_TYPED_RELATIONAL_SUBSPACES
```

Flattening policy:

```text
FORBIDDEN_BY_DEFAULT
```

The exact arithmetic subspace remains epistemically separate from measured or model-derived coordinates. The symmetric and antisymmetric 18-dimensional subspaces diagonalize the frozen pair-member swap algebraically.

Normative contract: `PHASENAV_VECTOR_SCHEMA_V2.json`.
Executable implementation: `phasenav_telescope/vector_schema_v2.py`.
Canonical public surface: `phasenav_telescope_v5/analysis/vector_schema.py`.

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

V8-A records an exact arithmetic audit of the shifts `{8,19,53,56}` in `Z/64Z`, including `56 = -8 (mod 64)`, `53 = 8 - 19 (mod 64)`, `v2(8)=v2(56)=3`, and the primality of `19` and `53`. Status: `EXACT_ARITHMETIC_ONLY`; no causal, physical, spectral, or prime-generation mechanism is asserted.

Machine-readable evidence: `PHASENAV_TELESCOPE_SHIFT_ARITHMETIC_AUDIT_V8A.json`.

## Tests

```text
python -m pytest -q
```

Current regression: **65/65 PASS**.

## Monograph

The maintained canonical LaTeX monograph is rooted at `monograph/main.tex`. Chapter 18 contains V7 identifiability, Chapter `18b` records V8-A half-duality feasibility and cyclic arithmetic, and Chapter `18c` formalizes PhaseNav Vector Schema V2.

## Architecture

See `ARCHITECTURE.md` for the canonical tree and extension rules.

## Repository rules

See `PROJECT_CONTRACT.md` and `AGENTS.md`. The repository is English-only. Technical artifacts contain implemented mechanisms, equations, measurements, test outcomes, and explicit verification state. Unsolicited interpretation is not added. Any requested interpretation included in repository artifacts must be marked `INTERPRETATION`.
