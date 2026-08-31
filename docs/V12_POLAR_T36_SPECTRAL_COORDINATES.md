# V12 Polar T36 Spectral Coordinates

## Status

`CANDIDATE_ONLY / ADDITIVE / FORWARD_SIGNAL_PRESERVING`

## Motivation

The canonical Gaussian PhaseNav spectral map `W = gaussian_phase_windows(n_bands)` has 36 rows but is strongly non-orthogonal. At 256 spectral bands the measured Gram condition number is approximately `5.826e14`. Direct inversion of the Gaussian channel coordinates therefore amplifies white spectral noise strongly.

Replacing the forward Gaussian map with an orthogonal basis was tested and rejected because it changed end-to-end source-reconstruction behaviour. V12 instead preserves the forward map exactly and only changes the coordinate representation used for analysis.

## Polar factorization

For the existing full-row-rank map

```text
W : R^36 -> R^B
```

V12 computes the unique polar factorization

```text
W = A Q
A = (W W^T)^(1/2)
Q Q^T = I_36
```

using the SVD `W = U S V^T`:

```text
A = U S U^T
Q = U V^T
```

For any 36D coefficient row vector `c`, define stable coordinates

```text
d = c A.
```

Then

```text
c W = d Q.
```

The Telescope forward spectrum is therefore unchanged. A spectrum already in the Gaussian T36 row space can be analyzed stably by

```text
d = y Q^T
```

without applying the ill-conditioned pseudoinverse of `W`.

## Live GREMLIN × PhaseNav × Terminal36D audit

The V12 candidate was evaluated on the active `/dev/shm/ciel_noema` generation using GREMLIN roles `MOLE`, `OWL`, and `MANTIS`, PhaseNav 36D probes, and the hash-exact Terminal36D V8 profile.

Measured at 256 bands:

- legacy Gram condition: `5.826256353653966e14`
- stable-coordinate Gram condition: `1.0000000000000018`
- factorization relative residual: `2.9081e-15`
- orthonormality relative residual: `1.5198e-15`
- forward-equivalence relative residual: `2.9362e-15`
- stable-analysis coordinate residual: `1.5248e-15`
- row-space reconstruction residual: `2.2241e-15`
- legacy coordinate white-noise variance gain: `2.4742307338815967e12`
- stable coordinate white-noise variance gain: `0.9999999999999998`

All frozen structural MANTIS gates passed.

## Rejected alternatives

Two stronger modifications were tested during candidate generation:

1. replacing the forward Gaussian basis with a QR-orthonormal basis;
2. replacing it with a symmetric Lowdin/polar orthonormal basis.

Both changed the transmitted spectral code. Although some weak-source and crosstalk metrics improved, strong-source reconstruction regressed in the historical diagnostic benchmark. They are therefore not the V12 implementation.

## Boundary

V12 adds a numerically stable analysis coordinate system for the existing T36 spectral subspace. It does not alter the Telescope forward signal and does not by itself promote any scientific claim.
