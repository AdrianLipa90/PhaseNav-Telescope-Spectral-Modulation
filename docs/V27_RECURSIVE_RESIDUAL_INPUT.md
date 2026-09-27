# PhaseNav Telescope Recursive Residual Input v27

Status: CANDIDATE / IMPLEMENTED / GREMLIN-v0.3 INPUT ADAPTER / NO PHYSICAL PROMOTION

Date: 2026-09-27

v27 converts a telescope observation plus independently measured instrument channels into a typed input packet for GREMLIN Recursive Residual Decomposition v0.3.

The adapter does not itself remove noise and does not classify a residual physically.

## Input surface

Required:

- observation [runs,bands];
- baseline forward model [runs,bands];
- measured per-run wavelength/pixel jitter;
- measured per-run gain;
- optional bad-pixel mask.

Only channels good in every run are retained.

## Frozen nuisance candidates

Two telescope nuisance components are constructed before the GREMLIN fit.

Gain:

[
N_g(t,lambda)=(g_t-1)M(t,lambda).
]

First-order wavelength jitter:

[
N_j(t,lambda)
=
-delta x_t,partial_lambda M(t,lambda).
]

Both are typed as instrument_channel and use the GREMLIN run_permutation null policy.

## Linearization firewall

The jitter term is first order only.

v27 fails closed when

[
max |delta x_t| > 0.5 mathrm{pixel}
]

by default.

Larger shifts require the existing exact/nonlinear instrument forward path rather than pretending that the derivative approximation remains valid.

## Provenance

The packet commits independently to:

- masked RAW;
- baseline model;
- gain nuisance component;
- jitter nuisance component;
- universally-good channel mask.

The packet does not infer nuisance channels from the residual itself.

## Recommended v0.3 acceptance surface

For telescope residual work the initial structural recommendation is

[
	ext{min holdout gain}=5	imes10^{-4},
]

[
	ext{min gain over typed-null q0.90}=3	imes10^{-4}.
]

These values are candidate engineering thresholds, not empirically calibrated discovery thresholds.

## Claim boundary

An accepted gain/jitter layer means only that the independently measured channel improves held-out predictive residuals beyond its typed null ensemble.

A residual that remains structured after those layers is still:

TELESCOPE_STRUCTURED_RESIDUAL_CANDIDATE_NOT_ASTROPHYSICAL.

It is not evidence by itself for an astrophysical modulation, new physics, or time fluctuations.
