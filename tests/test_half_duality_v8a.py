import numpy as np
from phasenav_telescope.unified_modulation import unified_operator_field
from phasenav_telescope.half_duality_v8a import (
    interleaved_pairs, shifted_nearest_pairs, half_offset_pairs, reversed_pairs,
    radial_pair_defect, random_null, feasibility_packet,
)

def _field():
    return unified_operator_field(1,64)[0]

def test_pairings_are_perfect_matchings():
    for fn in (interleaved_pairs,shifted_nearest_pairs,half_offset_pairs,reversed_pairs):
        flat=[x for p in fn() for x in p]
        assert sorted(flat)==list(range(36))

def test_interleaved_beats_local_shifted_pairing_for_reference_field():
    f=_field()
    assert radial_pair_defect(f,interleaved_pairs()) < radial_pair_defect(f,shifted_nearest_pairs())

def test_interleaved_beats_nonlocal_controls_for_reference_field():
    f=_field(); d=radial_pair_defect(f,interleaved_pairs())
    assert d < radial_pair_defect(f,half_offset_pairs())
    assert d < radial_pair_defect(f,reversed_pairs())

def test_random_null_is_deterministic_and_interleaved_low_tail():
    f=_field(); a=random_null(f,n=128,seed=1234); b=random_null(f,n=128,seed=1234)
    assert a==b
    assert a['z_score'] < -2.0

def test_packet_claim_boundary_and_status():
    p=feasibility_packet(_field(),n_random=64,seed=7)
    assert p['status']=='CANDIDATE_NOT_PROMOTED'
    assert 'does not identify telescope T36' in p['claim_boundary']
