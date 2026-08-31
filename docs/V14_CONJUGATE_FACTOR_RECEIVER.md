# V14 Conjugate-Factor Receiver

Status: `CANDIDATE_ONLY / FAIL_CLOSED_ON_ONE_PREREGISTERED_GATE`

V14 connects the already-versioned V9 conjugation-closed finite-product zeta field to the existing V13 Gaussian projection and mean/RMS factor-preserving code path. The legacy V3/V13 path remains available and unchanged.

The benchmark was preregistered before execution in `PHASENAV_TELESCOPE_CONJUGATE_FACTOR_RECEIVER_PREREG_V14.json`. It compares the existing V3/V13 code path with V14 through the same templates, amplitudes, instrument profile, noise seeds, calibrated dynamic basis, and amplitude estimator.

Fresh numerical replay over five frozen seed blocks, 64 positive trials and 64 null trials per seed, gave:

- weak-source RMSE ratio V14/V3: `0.9279530562`;
- strong-source RMSE ratio V14/V3: `0.9517309285`;
- null-crosstalk ratio V14/V3: `0.9492295541`;
- weak-source RMSE seed wins: `4/5`.

These end-to-end receiver metrics all satisfy their frozen gates. The remaining failure is the raw source-code cross-correlation gate: the maximum absolute source-code cross correlation changes from `0.0041175681` to `0.0063661008`, ratio `1.5460826929`, exceeding the frozen maximum `1.0`.

GREMLIN classification: `END_TO_END_IMPROVEMENT_WITH_SEPARABILITY_GATE_FAILURE`.

The next candidate should target source-space orthogonalization/whitening while preserving the measured V14 receiver improvements. No scientific promotion is made from this synthetic replay.
