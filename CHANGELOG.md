# Changelog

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
- Regression suite: 58/58 PASS.

## V7 - Identifiability & Spectral Equivalence Decomposition
- Added operator-by-operator shift decomposition for zeta, temporal, plasma, information, harmonic, and derived Lambda_K components.
- Added pre-instrument, post-instrument, and nuisance-reduced receiver correlations.
- Added one-factor-at-a-time receiver ablation analysis.
- Localized shifts +8 and +53 to `INSTRUMENT_LAYER_EQUIVALENCE` under the explicit V7 criterion.
- Preserved shifts +19 and +56 as polarity-reversed receiver equivalences.
- Regression suite: 48/48 PASS.
