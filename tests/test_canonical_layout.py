import math
import numpy as np
from phasenav_telescope_v5.operators.information import KAPPA_INFORMATION, information_operator
from phasenav_telescope_v5.modulation.unified_field import unified_operator_field
from phasenav_telescope_v5.modulation.t36_projection import unified_modulation_codes
from phasenav_telescope_v5.analysis.recurrence import lambda_kuramoto_state
from phasenav_telescope_v5.receiver.equivalence import receiver_quotient_geometry
from phasenav_telescope_v5.validation.pairwise_variance import estimate_pairwise_variance_scale


def test_canonical_kappa():
    assert KAPPA_INFORMATION == math.log(2.0)/(24.0*math.pi)
    assert np.isclose(abs(information_operator(0.37)), KAPPA_INFORMATION)


def test_unified_field_shape():
    f=unified_operator_field(2,32)
    assert f.shape==(2,32,36)


def test_t36_code_shape():
    c,p,f=unified_modulation_codes(2,32,144)
    assert c.shape==(2,32,144)
    assert p.shape==(2,32,36)
    assert f.shape==(2,32,36)


def test_lambda_kuramoto_collective_state_is_finite():
    _,p,_=unified_modulation_codes(1,32,144)
    state=lambda_kuramoto_state(p[0])
    assert np.all(np.isfinite(state["R"])) and np.all(np.isfinite(state["Psi"]))


def test_pairwise_variance_surface_is_canonical_and_finite():
    exposures=np.empty((2,4,36),dtype=np.float64)
    exposures[0]=1.0
    exposures[1]=-1.0
    predicted=np.ones_like(exposures)
    result=estimate_pairwise_variance_scale(exposures,predicted)
    assert result["alpha"]==2.0
