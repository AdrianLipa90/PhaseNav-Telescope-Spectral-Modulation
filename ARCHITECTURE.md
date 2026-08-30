# Canonical repository architecture

`phasenav_telescope_v5/` is the canonical modular surface for V5+ work. The
legacy `phasenav_telescope/` package remains temporarily for regression
compatibility while exact tested implementations are surfaced through the new
responsibility-oriented modules.

```text
phasenav_telescope_v5/
├── operators/
│   ├── information.py
│   ├── zeta.py
│   ├── zeta_conjugate_v9.py
│   ├── sigma.py
│   ├── temporal.py
│   ├── plasma.py
│   └── harmonics.py
├── modulation/
│   ├── unified_field.py
│   ├── conjugate_zeta_field_v9.py
│   ├── t36_projection.py
│   └── code_metrics.py
├── instrument/
│   ├── forward_model.py
│   ├── lsf.py
│   ├── temporal_response.py
│   ├── wavelength_jitter.py
│   └── noise.py
├── reconstruction/
│   ├── synchronous.py
│   ├── gls.py
│   └── covariance.py
├── validation/
│   ├── negative_controls.py
│   ├── threshold_calibration.py
│   ├── holdout.py
│   ├── injection_recovery.py
│   ├── detector_quality.py
│   ├── metrics.py
│   ├── pairwise_variance.py
│   └── conjugate_zeta_holdout_v9.py
├── data/
│   ├── fits_loader.py
│   ├── noema_projection.py
│   └── contracts.py
├── provenance/
│   ├── packet.py
│   └── manifest.py
├── analysis/
│   ├── recurrence.py
│   └── equivalence_classes.py
├── receiver/
│   ├── equivalence.py
│   └── nuisance_projection.py
├── benchmarks/
│   ├── v3_unified.py
│   └── v4_instrument.py
└── tests/
    └── test_canonical_layout.py
```

The `analysis/` and `receiver/` branches are the V6 additions. V8-B adds the
pairwise repeated-exposure variance calibration under `validation/`. V9 adds a
versioned conjugate-symmetric zeta operator, a matching candidate modulation
surface, and a preregistered fresh synthetic validation surface. The historical
V3 zeta operator and legacy implementations remain available for regression and
evidence lineage. Future results must extend this tree by responsibility rather
than creating new monolithic version modules.
