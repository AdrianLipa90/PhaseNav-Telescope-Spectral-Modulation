# Changelog

## Montgomery–Dyson Phase Spectroscopy v0.1 — Forced core / candidate telescope binding
- Added a downstream receiver diagnostic mapping explicitly unfolded line coordinates to unwrapped phase.
- Added the GUE pair-correlation reference and spectral form factor.
- Added finite prime-power reference channels omega=m log p with explicit-formula weights and a phase-scramble reverse control.
- Preserved the instrument forward model, reconstruction, frozen V7/V8/V9 controls, holdout criteria, and Vector Schema V2.
- Added code, six regression tests, provenance, documentation, and monograph Chapter 18g.
- Status remains CANDIDATE_NOT_PROMOTED; no telescope or astrophysical prime-generator claim is made.

## V9 Conjugate-Symmetric Zeta Surrogate — Candidate
- Added a versioned finite-product zeta candidate whose root set is closed under complex conjugation; the historical V3 operator remains unchanged.
- Preregistered fresh calibration seeds `[1409,1511,1601,1709,1801]` and fresh holdout seeds `[1901,2003,2111,2203,2309]` before executing the new holdout.
- Froze the existing V8-A pairing, shifted-nearest control, detector statistic, source/frame counts, and success criteria; added an operator covariance gate `relative residual <= 1e-12`.
- The conjugate-closed finite product satisfies `Z(conj(s)) = conj(Z(s))` to relative residual `1.6923820041499879e-16` in the frozen probe.
- Fresh post-preregistration numerical replay: global win fraction `0.875`, median ratio `0.8685873939731033`; aggregate frozen gate PASS.
- Per profile: ideal PASS `1.00`, baseline PASS `0.875`, low-noise PASS `1.00`, stress FAIL `0.625`; stress remains the profile-level bottleneck.
- Historical V8-A holdout data are excluded from V9 promotion evidence, and no V7 shift labels are used.
- V9 remains `CANDIDATE_NOT_PROMOTED` until the full repository regression suite passes on the branch. The replay is synthetic and is not repository CI, laboratory, telescope, analytic-zeta, or independent validation.
- Added canonical operator/modulation/validation surfaces, tests, preregistration, machine-readable replay evidence, architecture updates, and monograph Chapter 18f.

## V8-B Pairwise Exposure Variance Calibration — Candidate
- Added a repeated-exposure variance calibration that cancels the shared source signal exactly through pairwise exposure differences before estimating the detector variance scale.
- Uses `Var(y_i-y_j)=Var(e_i)+Var(e_j)` for independent repeated-exposure noise and excludes channels declared bad in either member of each exposure pair.
- Preserves the V8-A calibration/holdout seed split, interleaved pairing, shifted-nearest control, noise-aware holdout statistic, and frozen success criteria; no V7 shift labels are used.
- Added exact unit-test coverage for invariance under addition of an arbitrary signal shared by all exposures and for a known pairwise-variance case.
- Added canonical validation surface `phasenav_telescope_v5/validation/pairwise_variance.py`, regression-compatible implementation `phasenav_telescope/pairwise_variance_v8b.py`, machine-readable numerical replay, and monograph Chapter 18e.
- Local numerical replay against the current synthetic equations moved the global win fraction from `0.65625` to `0.6875` and the median ratio from `0.965597` to `0.938863`; the frozen gate still FAILS and the candidate remains unpromoted.
- The numerical replay is not a repository CI receipt, telescope observation, laboratory measurement, or independent validation.

## V8-A Preregistered Multi-Exposure Holdout
- Preregistered the holdout before execution in `PHASENAV_TELESCOPE_MULTI_EXPOSURE_PREREG_V8A.json`.
- Froze disjoint calibration seeds `[401,503,607,709,811]` and holdout seeds `[907,1009,1103,1201,1301]` before evaluating the holdout.
- Kept the frozen interleaved pairing, shifted-nearest control, five holdout exposures per source/profile, and the unchanged gate `win_fraction >= 0.80` with median ratio `< 1`.
- Estimated one calibration-only detector-variance scale per synthetic profile; no holdout observation entered calibration.
- Prospective synthetic holdout result: global win fraction `0.65625`, median ratio `0.965597`; therefore FAIL under the frozen criterion.
- Per profile: ideal PASS `1.00`, baseline FAIL `0.50`, low-noise FAIL `0.75`, stress FAIL `0.375`.
- Status `MULTI_EXPOSURE_HOLDOUT_FAIL_CLOSED`; promotion remains `CANDIDATE_NOT_PROMOTED`; shift-reveal gate remains `NOT_OPEN`.
- No V7 shift labels were used. The holdout is internal to the same synthetic instrument model and is not laboratory, telescope, or externally independent validation.
- Added executable implementation, canonical analysis surface, machine-readable evidence, regression tests, and monograph Chapter 18d.
- Full regression suite: 91/91 PASS.

## V8-A Detector-Noise-Aware Pair Statistic
- Derived a noise-aware pair statistic from the existing synthetic spectrograph noise model without changing the frozen interleaved pairing and without using V7 shift labels.
- Propagated model channel covariance into the log-gain ratio with a delta-method variance, subtracted the predicted noise contribution via `max(h^2-Var(h),0)`, and used reliability weight `1/(1+Var(h))`.
- Excluded pair terms touching detector channels declared bad by the instrument metadata.
- Preserved the preregistered gate `win_fraction >= 0.80` and `median ratio < 1`; no threshold was changed after observing the result.
- Aggregate stochastic result: win fraction `0.78125`, median ratio `0.867637`; therefore FAIL under the frozen criterion despite partial recovery.
- Per profile: ideal PASS `1.00`, baseline FAIL `0.65`, low-noise PASS `0.80`, stress FAIL `0.675`.
- Status `NOISE_AWARE_PARTIAL_RECOVERY_FAIL_CLOSED`; promotion remains `CANDIDATE_NOT_PROMOTED`; shift-reveal gate remains `NOT_OPEN`.
- Added machine-readable evidence, canonical analysis surface, tests, and monograph updates.
- Full regression suite: 85/85 PASS.

## V8-A Robustness and Stochastic Ablation
- Froze the pair-geometry robustness criterion before re-use of V7 shift labels: `win_fraction >= 0.80` and `median(C_int/C_shift) < 1`.
- Added frame-count robustness over 40 configurations: PASS, win fraction 1.00.
- Added bounded one-factor operator perturbations over 80 configurations: PASS, win fraction 1.00.
- Added deterministic instrument-resolution robustness over 120 LSF/temporal-memory configurations: PASS, win fraction 1.00.
- Added full stochastic detector robustness over 160 source/profile/seed configurations: FAIL under the frozen criterion, win fraction 0.63125.
- Added stochastic-path ablation: jitter-only and gain-only retain the pair advantage, while detector-noise cases fail the frozen gate.
- Recorded model-level classification `MODEL_NOISE_LIMITED`; no real-instrument validation claim is made.
- Kept promotion status `CANDIDATE_NOT_PROMOTED` and shift-reveal gate `NOT_OPEN`.
- Added `PHASENAV_TELESCOPE_HALF_DUALITY_ROBUSTNESS_V8A.json`, canonical robustness analysis surface, tests, and monograph updates.
- Full regression suite: 79/79 PASS.

## Monograph SoT Synchronization
- Synchronized the maintained monograph with the current V7, V8-A, Vector Schema V2, and Vector Algebra V2 state.
- Replaced stale current-state language while preserving historical V4-V8 measurements and stage-local receipts.
- Closed the obsolete open-gate statement for shifts +8 and +53 and recorded the V7 `INSTRUMENT_LAYER_EQUIVALENCE` localization as the current measured model result.
- Updated provenance, canonical architecture, testing strategy, operational status, validation matrix, repository responsibilities, and current repository statement.
- Updated the monograph head to Vector Schema V2 + Vector Algebra V2 with current full regression status `72/72 PASS`.
- Added `MONOGRAPH_SOT_SYNC_RECEIPT.json` and verified a 55-page inspection build by PDF preflight and rendered-page inspection.

## PhaseNav Vector Schema V2
- Preserved the canonical 36-dimensional phase core instead of arbitrarily increasing the flat vector dimension.
- Added typed relational subspaces for pair log-gain geometry, symmetric and antisymmetric involution modes, recurrence/identifiability metrics, exact cyclic arithmetic, and instrument transforms.
- Completed the pair operator algebra with `X^2=I`, projectors `P_plus=(I+X)/2`, `P_minus=(I-X)/2`, projector idempotence/orthogonality, resolution of identity, inverse pair analysis/synthesis, swap eigenvalues `+1/-1`, and Hermitian norm conservation.
- Added explicit epistemic typing so exact arithmetic coordinates remain separate from measured/derived coordinates.
- Set default architecture to `36D_CORE_PLUS_TYPED_RELATIONAL_SUBSPACES`.
- Set flattening policy to `FORBIDDEN_BY_DEFAULT`.
- Added normative machine-readable contract `PHASENAV_VECTOR_SCHEMA_V2.json`.
- Added executable schema/algebra implementations, canonical modular analysis surfaces, regression tests, and monograph Chapter 18c.
- Full regression suite: 72/72 PASS.

## V8-A - Half-Duality Pair-Geometry Feasibility
- Added a frozen interleaved 18-pair telescope probe derived from the complementary-pair form used in the Secret-of-a-Half PhaseNav construction.
- Kept the telescope modulation generator unchanged.
- Added the radial pair defect based on logarithmic gain ratios.
- Added deterministic null controls: shifted nearest-neighbour, half-offset, reversed, and random perfect matchings.
- Rejected naive spectral reflection `k -> 35-k` as a unified-field involution after a failed covariance check.
- Multi-source feasibility: interleaved pairing beat the shifted nearest-neighbour control for all 8 supported source labels.
- Random-perfect-matching z-scores ranged from approximately -2.99 to -4.11 in the frozen 512-matching null bank.
- Added an exact `Z/64Z` shift-arithmetic audit for `{8,19,53,56}`, including additive inverses, gcd, 2-adic valuation, primality, and the exact relations `56=-8` and `53=8-19 (mod 64)`; status `EXACT_ARITHMETIC_ONLY`.
- Status remains `CANDIDATE_NOT_PROMOTED`; no canonical identification between telescope T36 and the Secret-of-a-Half theta state is asserted.
- Added machine-readable evidence, canonical analysis surfaces, tests, and monograph Chapter 18b.
- Regression suite: 58/58 PASS.

## V7 - Identifiability & Spectral Equivalence Decomposition
- Added operator-by-operator shift decomposition for zeta, temporal, plasma, information, harmonic, and derived Lambda_K components.
- Added pre-instrument, post-instrument, and nuisance-reduced receiver correlations.
- Added one-factor-at-a-time receiver ablation analysis.
- Localized shifts +8 and +53 to `INSTRUMENT_LAYER_EQUIVALENCE` under the explicit V7 criterion.
- Preserved shifts +19 and +56 as polarity-reversed receiver equivalences.
- Added machine-readable V7 evidence and updated monograph Chapter 18.
- Regression suite: 48/48 PASS.

## V6.1 - Modular Architecture and Full Monograph
- Added canonical `phasenav_telescope_v5/` responsibility-oriented package tree.
- Split public surfaces into operators, modulation, instrument, reconstruction, validation, data, provenance, analysis, receiver, and benchmarks.
- Added V6 recurrence/equivalence analysis modules without creating another monolithic version module.
- Added canonical-layout integration tests.
- Expanded maintained LaTeX monograph to 45 A4 pages covering equations, architecture, V1-V6 trajectory, validation, recurrence, receiver quotient geometry, data contracts, provenance, testing, and reproducibility.
- Local regression after modularization: 42/42 PASS.

## V6 - Recurrence Decomposition
- Added Lambda_K collective-field recurrence diagnostics.
- Added epsilon microstate decomposition.
- Added receiver quotient analysis.
- Separated polarity quotient aliases from same-polarity observational degeneracies.
- Regression suite: 38/38 PASS.

## V5 - Validation & Real-Data Gate
- Added disjoint train/calibration/holdout validation.
- Added frozen threshold calibration and negative-control bank.
- Added targeted profile-improvement statistic, FITS-ready contracts, GLS support, injection-recovery, and provenance packets.

## V4 - Instrument-Aware Forward Model
- Added calibrated instrument forward basis, spectral LSF, temporal response, wavelength jitter, gain drift, correlated/heteroskedastic noise, and bad-pixel handling.

## V3 - Unified Modulation
- Integrated Sigma, complex Zeta phase, temporal modulation, plasma/environmental coupling, harmonic carrier, and the canonical information/intention operator.

## V2 - Modulation/Demodulation
- Reframed the project from static-line classification to coded spectral modulation, source mixing, synchronous demodulation, and source separation.

## V1 - Spectral Detector Prototype
- Established vectorized spectral processing and fail-closed input contracts.
- Validation identified loss of detection information in the original scalar quadrature magnitude.
