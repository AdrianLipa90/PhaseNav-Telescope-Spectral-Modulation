# PhaseNav Telescope Spectral Modulation

Private project repository for PhaseNav coded spectral modulation, instrument-aware reconstruction, validation, recurrence decomposition, identifiability, receiver equivalence analysis, half-duality feasibility, exact cyclic arithmetic, typed vector geometry, and preregistered robustness/holdout testing.

## Current head

**V8-A Preregistered Multi-Exposure Holdout / PhaseNav Vector Schema V2 architecture**

Canonical package: `phasenav_telescope_v5/`.

The responsibility-oriented package contains:

- `operators/` - information, zeta, Sigma, temporal, plasma, and harmonic operators;
- `modulation/` - unified field, T36 projection, and code metrics;
- `instrument/` - forward model, LSF, temporal response, wavelength jitter, and noise;
- `reconstruction/` - synchronous demodulation, GLS, and covariance utilities;
- `validation/` - controls, frozen threshold calibration, holdout, injection-recovery, detector quality, and metrics;
- `data/` - FITS adapter, NOEMA/T36 projection hook, and validated contracts;
- `provenance/` - evidence packets and SHA-256 manifests;
- `analysis/` - V6 recurrence/equivalence decomposition, V7 identifiability localization, V8-A half-duality feasibility/robustness/noise-aware/multi-exposure analysis, exact cyclic arithmetic, PhaseNav Vector Schema V2, and completed vector algebra;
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

## V7 measured localization

For the current calibrated instrument model, shifts `+8` and `+53` satisfy the explicit `INSTRUMENT_LAYER_EQUIVALENCE` criterion. Shifts `+19` and `+56` remain polarity-reversed receiver equivalences.

## V8-A frozen pair geometry and robustness

V8-A retains the frozen interleaved 18-pair probe. Before any V7 shift labels were re-used, the robustness criterion was frozen at `win_fraction >= 0.80` and `median(C_int/C_shift) < 1`.

Field/frame-count, bounded operator-perturbation, and deterministic instrument-resolution axes all passed with `win_fraction = 1.00`. The full stochastic detector axis did not pass (`win_fraction = 0.63125`). Ablation retained the pair advantage for jitter-only and gain-only paths but lost it when detector noise was added, yielding the model-level classification `MODEL_NOISE_LIMITED`.

A detector-noise-aware statistic derived from the same synthetic noise model improved the stochastic median ratio to approximately `0.867637`, but its frozen win-fraction gate remained unmet at `0.78125 < 0.80`.

## V8-A preregistered multi-exposure holdout

Before holdout execution, a new protocol was committed with disjoint calibration seeds `[401,503,607,709,811]` and holdout seeds `[907,1009,1103,1201,1301]`. The frozen pairing, shifted-nearest control, five holdout exposures per source/profile, and the unchanged `0.80` / median-`<1` gate were preregistered and were not modified after the result.

Calibration-only variance scales were `ideal=1.0`, `baseline=0.806626`, `low_noise=0.853912`, and `stress=0.772465`. The prospective holdout produced global `win_fraction = 0.65625` and median ratio `0.965597`; therefore it failed the frozen gate. Profile win fractions were ideal `1.00`, baseline `0.50`, low-noise `0.75`, and stress `0.375`.

Status: `MULTI_EXPOSURE_HOLDOUT_FAIL_CLOSED`; promotion remains `CANDIDATE_NOT_PROMOTED`; the V7 shift-reveal gate remains `NOT_OPEN`. No V7 shift labels were used in the holdout. This is a prospective holdout within the same synthetic instrument model, not laboratory, telescope, or externally independent validation.

Preregistration: `PHASENAV_TELESCOPE_MULTI_EXPOSURE_PREREG_V8A.json`.
Evidence: `PHASENAV_TELESCOPE_MULTI_EXPOSURE_HOLDOUT_V8A.json`.
Implementation: `phasenav_telescope/multi_exposure_holdout_v8a.py`.
Canonical analysis surface: `phasenav_telescope_v5/analysis/multi_exposure_holdout.py`.

## Tests

```text
python -m pytest -q
```

Current regression: **91/91 PASS**.

## Monograph

The maintained canonical LaTeX monograph is rooted at `monograph/main.tex`. Chapter 18 contains V7 identifiability, Chapter `18b` records V8-A feasibility/robustness/noise-aware analysis, Chapter `18c` formalizes PhaseNav Vector Schema V2 and its completed operator algebra, and Chapter `18d` records the preregistered multi-exposure holdout.

## Repository rules

See `PROJECT_CONTRACT.md` and `AGENTS.md`. The repository is English-only. Technical artifacts contain implemented mechanisms, equations, measurements, test outcomes, and explicit verification state. Unsolicited interpretation is not added. Any requested interpretation included in repository artifacts must be marked `INTERPRETATION`.


## Informational phase / EB-orbital spectral cross-reference

The typed downstream readout contract is documented at `docs/INFORMATIONAL_PHASE_EB_ORBITAL_SPECTRAL_CROSSWALK.md`. It preserves all existing V7/V8-A instrument and holdout results while allowing a separately frozen upstream phase/chemistry/orbital model to provide spectral predictions for independent receiver evaluation.


## Montgomery–Dyson phase spectroscopy — forced core / candidate telescope binding

The canonical receiver-side implementation is phasenav_telescope_v5/analysis/phase_spectroscopy.py with contract docs/MONTGOMERY_DYSON_PHASE_SPECTROSCOPY_V0_1.md and monograph Chapter 18g. The layer is downstream-only and does not alter the instrument model, reconstruction, frozen holdouts, or Vector Schema V2.


Phase-spectroscopy status refinement: the shared sine-kernel pair law is now DERIVED_IN_FRAMEWORK / FORCED_PREDICTION from the Hardy–CAR sector. Telescope/astrophysical realization of that sector remains CANDIDATE and is not inferred from synthetic receiver tests.
