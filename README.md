# PhaseNav Telescope Spectral Modulation

Private project repository for PhaseNav coded spectral modulation, instrument-aware reconstruction, validation, recurrence decomposition, identifiability, receiver equivalence analysis, half-duality feasibility, exact cyclic arithmetic, typed vector geometry, and preregistered robustness testing.

## Current head

**V8-A Noise-Aware Pair Robustness / PhaseNav Vector Schema V2 architecture**

Canonical package: `phasenav_telescope_v5/`.

The responsibility-oriented package contains:

- `operators/` - information, zeta, Sigma, temporal, plasma, and harmonic operators;
- `modulation/` - unified field, T36 projection, and code metrics;
- `instrument/` - forward model, LSF, temporal response, wavelength jitter, and noise;
- `reconstruction/` - synchronous demodulation, GLS, and covariance utilities;
- `validation/` - controls, frozen threshold calibration, holdout, injection-recovery, detector quality, and metrics;
- `data/` - FITS adapter, NOEMA/T36 projection hook, and validated contracts;
- `provenance/` - evidence packets and SHA-256 manifests;
- `analysis/` - V6 recurrence/equivalence decomposition, V7 identifiability localization, V8-A half-duality feasibility/robustness/noise-aware pair analysis, exact cyclic arithmetic, PhaseNav Vector Schema V2, and completed vector algebra;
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

Architecture: `36D_CORE_PLUS_TYPED_RELATIONAL_SUBSPACES`.
Flattening policy: `FORBIDDEN_BY_DEFAULT`.

The pair algebra is complete. With pair-member swap `X`, the projectors `P_plus=(I+X)/2` and `P_minus=(I-X)/2` satisfy involution, idempotence, orthogonality, resolution of identity, inverse pair analysis/synthesis, swap eigenvalues `+1/-1`, and Hermitian norm conservation.

Normative schema: `PHASENAV_VECTOR_SCHEMA_V2.json`.
Schema implementation: `phasenav_telescope/vector_schema_v2.py`.
Algebra implementation: `phasenav_telescope/vector_algebra_v2.py`.
Canonical algebra surface: `phasenav_telescope_v5/analysis/vector_algebra.py`.

## V7 measured localization

For the current calibrated instrument model, shifts `+8` and `+53` satisfy the explicit `INSTRUMENT_LAYER_EQUIVALENCE` criterion. Shifts `+19` and `+56` remain polarity-reversed receiver equivalences.

## V8-A frozen pair geometry and robustness

V8-A retains the frozen interleaved 18-pair probe. Before any V7 shift labels were re-used, the robustness criterion was frozen at `win_fraction >= 0.80` and `median(C_int/C_shift) < 1`.

Field/frame-count, bounded operator-perturbation, and deterministic instrument-resolution axes all passed with `win_fraction = 1.00`. The full stochastic detector axis did not pass (`win_fraction = 0.63125`). Ablation retained the pair advantage for jitter-only and gain-only paths but lost it when detector noise was added, yielding the model-level classification `MODEL_NOISE_LIMITED`.

A detector-noise-aware statistic was then derived directly from the current synthetic noise model using delta-method propagation for the log-gain ratio, subtraction of predicted noise energy, reliability weighting, and declared bad-pixel masking. It improved the aggregate stochastic median ratio to `0.867637`, but the frozen win-fraction gate remained unmet at `0.78125 < 0.80`. Profile results were: ideal PASS `1.00`, baseline FAIL `0.65`, low-noise PASS `0.80`, stress FAIL `0.675`.

Status: `NOISE_AWARE_PARTIAL_RECOVERY_FAIL_CLOSED`; promotion remains `CANDIDATE_NOT_PROMOTED`; the V7 shift-reveal gate remains `NOT_OPEN`. No V7 shift labels were used in construction or evaluation of this statistic.

Evidence: `PHASENAV_TELESCOPE_HALF_DUALITY_ROBUSTNESS_V8A.json` and `PHASENAV_TELESCOPE_NOISE_AWARE_PAIR_V8A.json`.

## Tests

```text
python -m pytest -q
```

Current regression: **85/85 PASS**.

## Monograph

The maintained canonical LaTeX monograph is rooted at `monograph/main.tex`. Chapter 18 contains V7 identifiability, Chapter `18b` records V8-A half-duality feasibility, cyclic arithmetic, robustness, stochastic-path ablation, and detector-noise-aware pair analysis, and Chapter `18c` formalizes PhaseNav Vector Schema V2 and its completed operator algebra.

## Repository rules

See `PROJECT_CONTRACT.md` and `AGENTS.md`. The repository is English-only. Technical artifacts contain implemented mechanisms, equations, measurements, test outcomes, and explicit verification state. Unsolicited interpretation is not added. Any requested interpretation included in repository artifacts must be marked `INTERPRETATION`.
