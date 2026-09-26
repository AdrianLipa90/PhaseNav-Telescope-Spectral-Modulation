# V26 NIRSpec BOTS empirical nuisance firewall

Date: 2026-09-27

Status: EXTERNAL-INSTRUMENT CONTROL SURFACE / NO SCIENTIFIC PROMOTION

This note binds the residual-preserving adapter to documented NIRSpec BOTS nuisance behavior.

Authoritative external sources:

1. STScI, NIRSpec BOTS Known Issues:
   https://jwst-docs.stsci.edu/known-issues/nirspec-known-issues/nirspec-bots-known-issues

   The current documentation describes 1/f detector noise that can appear as vertical striping in BOTS rate images and can propagate into extracted 1-D spectra as irregular wavelength-dependent undulation. The JWST pipeline provides clean_flicker_noise mitigation.

2. STScI, NIRSpec BOTS Calibration Status:
   https://jwst-docs.stsci.edu/jwst-calibration-status/nirspec-calibration-status/nirspec-bots-calibration-status

   The calibration-status page reports typical measured count-rate drifts and sub-pixel trace-location stability for BOTS observations.

Consequences for residual spectroscopy:

- a wavelength-dependent residual undulation cannot be treated as astrophysical before a 1/f/flicker-noise control;
- slow count-rate trends require an explicit gain/drift nuisance channel;
- sub-pixel trace motion requires a wavelength/pixel-shift control;
- residual structure that survives those controls remains unresolved, not astrophysical by default;
- post-acquisition injection recovery tests detectability on the observed background but do not prove that a natural acquired signal has the injected origin.

This firewall is consistent with the repository's existing V19/V21/V20/V25 provenance boundaries.
