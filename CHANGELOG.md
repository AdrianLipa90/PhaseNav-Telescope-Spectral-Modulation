# Changelog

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
