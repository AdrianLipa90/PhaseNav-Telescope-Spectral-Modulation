# PhaseNav Telescope Residual-Preserving Adapter v26

Status: CANDIDATE / IMPLEMENTED / INTERPRETATION-LAST

Consumes GREMLIN_RESIDUAL_PRESERVING_SPECTROSCOPY_V0_2.

The adapter binds the shared residual layer to telescope-specific confounds already represented by the repository instrument stack:

- LSF/spectral response;
- wavelength or detector-pixel jitter;
- gain drift;
- bad-pixel mask;
- read, shot and correlated detector noise;
- timestamps/clock;
- sampling/alias control;
- known spectral-template control.

A complete control surface does not establish an astrophysical signal.

UNRESOLVED_STRUCTURED_CANDIDATE and PERSISTENT_OFFSET_CANDIDATE become only:

TELESCOPE_STRUCTURED_RESIDUAL_CANDIDATE_NOT_ASTROPHYSICAL.

Instrument-linked and drift-linked residuals remain telescope systematic candidates.

This is compatible with V19 x1dints, V21 rateints, V20 real-background injection and V25 public-rateints orchestration. It does not change their existing provenance boundaries. In particular, post-acquisition injection recovery remains a detectability test, not evidence that the observatory acquired a naturally occurring PhaseNav modulation.
