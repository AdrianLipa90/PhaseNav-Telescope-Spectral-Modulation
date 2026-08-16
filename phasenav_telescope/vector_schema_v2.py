from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import numpy as np

from .core import T36, SpectralInputError
from .half_duality_v8a import interleaved_pairs, validate_pairing
from .shift_arithmetic_v8a import shift_record

SCHEMA = "PHASENAV_VECTOR_SCHEMA_V2"
PAIR_COUNT = T36 // 2
RECURRENCE_KEYS = (
    "D_R", "D_Psi", "D_epsilon", "D_dot_epsilon", "D_W",
    "D_Z", "D_tau", "D_H", "rho_pre", "rho_post", "rho_recv",
)
INSTRUMENT_KEYS = (
    "rho_pre", "rho_post", "delta_rho",
    "pair_defect_pre", "pair_defect_post", "delta_pair_defect",
)


@dataclass(frozen=True)
class TypedSubvector:
    name: str
    values: Any
    dimension: int
    scalar_type: str
    epistemic_status: str
    provenance: str


@dataclass(frozen=True)
class PhaseNavVectorPacketV2:
    schema: str
    core: TypedSubvector
    pair_geometry: TypedSubvector
    involution_symmetric: TypedSubvector
    involution_antisymmetric: TypedSubvector
    recurrence: TypedSubvector | None = None
    arithmetic: TypedSubvector | None = None
    instrument: TypedSubvector | None = None

    def validate(self) -> None:
        if self.schema != SCHEMA:
            raise SpectralInputError("invalid PhaseNav Vector Schema V2 identifier")
        required = {
            "core_phase_36": (self.core, T36),
            "pair_log_gain_ratio_18": (self.pair_geometry, PAIR_COUNT),
            "involution_symmetric_18": (self.involution_symmetric, PAIR_COUNT),
            "involution_antisymmetric_18": (self.involution_antisymmetric, PAIR_COUNT),
        }
        for expected_name, (sub, expected_dim) in required.items():
            if sub.name != expected_name or sub.dimension != expected_dim:
                raise SpectralInputError(f"invalid {expected_name} subvector")
        if self.recurrence is not None and self.recurrence.dimension != len(RECURRENCE_KEYS):
            raise SpectralInputError("invalid recurrence subvector dimension")
        if self.instrument is not None and self.instrument.dimension != len(INSTRUMENT_KEYS):
            raise SpectralInputError("invalid instrument subvector dimension")


def _field(field: np.ndarray) -> np.ndarray:
    f = np.asarray(field, dtype=np.complex128)
    if f.ndim != 2 or f.shape[1] != T36 or not np.all(np.isfinite(f)):
        raise SpectralInputError("field must be finite with shape (frames,36)")
    return f


def core_phase_subvector(field: np.ndarray) -> TypedSubvector:
    f = _field(field)
    return TypedSubvector(
        name="core_phase_36", values=np.angle(f), dimension=T36,
        scalar_type="angle_rad", epistemic_status="DERIVED_EXACT_FROM_INPUT",
        provenance="complex field -> component phase",
    )


def pair_geometry_subvector(field: np.ndarray, pairs=None) -> TypedSubvector:
    f = _field(field)
    p = validate_pairing(interleaved_pairs() if pairs is None else pairs)
    amp = np.maximum(np.abs(f), np.finfo(np.float64).tiny)
    vals = np.stack([np.log(amp[:, a] / amp[:, b]) for a, b in p], axis=1)
    return TypedSubvector(
        name="pair_log_gain_ratio_18", values=vals, dimension=PAIR_COUNT,
        scalar_type="real_log_ratio", epistemic_status="DERIVED_EXACT_FROM_INPUT",
        provenance="frozen complementary-pair gain ratios",
    )


def involution_subvectors(field: np.ndarray, pairs=None) -> tuple[TypedSubvector, TypedSubvector]:
    f = _field(field)
    p = validate_pairing(interleaved_pairs() if pairs is None else pairs)
    root2 = np.sqrt(2.0)
    sym = np.stack([(f[:, a] + f[:, b]) / root2 for a, b in p], axis=1)
    anti = np.stack([(f[:, a] - f[:, b]) / root2 for a, b in p], axis=1)
    return (
        TypedSubvector(
            name="involution_symmetric_18", values=sym, dimension=PAIR_COUNT,
            scalar_type="complex", epistemic_status="DERIVED_EXACT_FROM_INPUT",
            provenance="pair basis eigenvalue +1 under member swap",
        ),
        TypedSubvector(
            name="involution_antisymmetric_18", values=anti, dimension=PAIR_COUNT,
            scalar_type="complex", epistemic_status="DERIVED_EXACT_FROM_INPUT",
            provenance="pair basis eigenvalue -1 under member swap",
        ),
    )


def recurrence_subvector(values: Mapping[str, float]) -> TypedSubvector:
    missing = [k for k in RECURRENCE_KEYS if k not in values]
    if missing:
        raise SpectralInputError("missing recurrence metrics: " + ", ".join(missing))
    vec = np.asarray([float(values[k]) for k in RECURRENCE_KEYS], dtype=np.float64)
    if not np.all(np.isfinite(vec)):
        raise SpectralInputError("recurrence metrics must be finite")
    return TypedSubvector(
        name="recurrence_identifiability_11", values=vec, dimension=len(RECURRENCE_KEYS),
        scalar_type="real_metric", epistemic_status="MEASURED_DERIVED",
        provenance="V6-V7 recurrence and receiver-identifiability metrics",
    )


def arithmetic_subvector(shift: int, modulus: int = 64) -> TypedSubvector:
    sig = shift_record(int(shift), int(modulus))
    keys = ("delta", "additive_inverse", "gcd_with_modulus", "v2", "is_prime", "is_unit_mod_modulus", "modulus")
    vals = tuple(sig[k] for k in keys)
    return TypedSubvector(
        name="cyclic_arithmetic_7", values=vals, dimension=len(keys),
        scalar_type="exact_integer_boolean", epistemic_status="EXACT",
        provenance="V8-A exact cyclic arithmetic audit",
    )


def instrument_subvector(*, rho_pre: float, rho_post: float, pair_defect_pre: float, pair_defect_post: float) -> TypedSubvector:
    vals = np.asarray([
        float(rho_pre), float(rho_post), float(rho_post) - float(rho_pre),
        float(pair_defect_pre), float(pair_defect_post), float(pair_defect_post) - float(pair_defect_pre),
    ], dtype=np.float64)
    if not np.all(np.isfinite(vals)):
        raise SpectralInputError("instrument metrics must be finite")
    return TypedSubvector(
        name="instrument_transform_6", values=vals, dimension=len(INSTRUMENT_KEYS),
        scalar_type="real_metric", epistemic_status="MEASURED_DERIVED",
        provenance="pre/post instrument correlation and pair-defect deltas",
    )


def build_vector_packet_v2(
    field: np.ndarray, *, recurrence: Mapping[str, float] | None = None,
    shift: int | None = None, modulus: int = 64, instrument: Mapping[str, float] | None = None,
) -> PhaseNavVectorPacketV2:
    core = core_phase_subvector(field)
    pair = pair_geometry_subvector(field)
    sym, anti = involution_subvectors(field)
    packet = PhaseNavVectorPacketV2(
        schema=SCHEMA, core=core, pair_geometry=pair,
        involution_symmetric=sym, involution_antisymmetric=anti,
        recurrence=None if recurrence is None else recurrence_subvector(recurrence),
        arithmetic=None if shift is None else arithmetic_subvector(shift, modulus),
        instrument=None if instrument is None else instrument_subvector(**instrument),
    )
    packet.validate()
    return packet


def schema_contract() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "architecture": "36D_CORE_PLUS_TYPED_RELATIONAL_SUBSPACES",
        "flattening_policy": "FORBIDDEN_BY_DEFAULT",
        "subspaces": {
            "core_phase_36": {"dimension": 36, "type": "angle_rad"},
            "pair_log_gain_ratio_18": {"dimension": 18, "type": "real_log_ratio"},
            "involution_symmetric_18": {"dimension": 18, "type": "complex", "swap_eigenvalue": +1},
            "involution_antisymmetric_18": {"dimension": 18, "type": "complex", "swap_eigenvalue": -1},
            "recurrence_identifiability_11": {"dimension": 11, "type": "real_metric", "optional": True},
            "cyclic_arithmetic_7": {"dimension": 7, "type": "exact_integer_boolean", "optional": True},
            "instrument_transform_6": {"dimension": 6, "type": "real_metric", "optional": True},
        },
        "invariants": [
            "T36 core dimension remains 36",
            "pair geometry uses a perfect matching of 36 channels",
            "symmetric/antisymmetric pair basis diagonalizes member swap",
            "arithmetic coordinates are exact and are not physical-mechanism claims",
            "measured and exact subspaces retain distinct epistemic status",
        ],
    }
