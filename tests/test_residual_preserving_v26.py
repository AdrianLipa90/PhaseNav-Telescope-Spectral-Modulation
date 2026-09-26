from phasenav_telescope.residual_preserving_v26 import assess_telescope_residual
from phasenav_telescope.instrument import SpectrographProfile

def packet(cls="UNRESOLVED_STRUCTURED_CANDIDATE",cc=None):
    return {
        "schema":"GREMLIN_RESIDUAL_PRESERVING_SPECTROSCOPY_V0_2",
        "classification":cls,
        "analysis_sha256":"a"*64,
        "commitments":{"raw_sha256":"b"*64,"model_sha256":"c"*64,"residual_sha256":"d"*64},
        "metrics":{"cross_channel_coherence":cc or {}},
        "policy":{
            "raw_preserved":True,
            "residual_preserved":True,
            "analysis_copy_allowed":True,
            "destructive_denoising":False,
            "interpretation_last":True,
            "new_physics_from_residual_only":False,
            "time_fluctuation_claim_allowed":False,
        },
    }

def controls():
    return {
        "wavelength_jitter_channel":True,
        "gain_channel":True,
        "bad_pixel_mask":True,
        "timestamps":True,
        "alias_control":True,
        "known_template_control":True,
    }

def test_v26_complete_structure_is_not_astrophysical():
    out=assess_telescope_residual(packet(),instrument_profile=SpectrographProfile().to_dict(),observational_controls=controls())
    assert out["control_complete"]
    assert out["status"]=="TELESCOPE_STRUCTURED_RESIDUAL_CANDIDATE_NOT_ASTROPHYSICAL"
    assert out["claims"]["astrophysical_modulation_established"] is False

def test_v26_missing_clock_and_alias_blocks_holdout_surface():
    c=controls(); c["timestamps"]=False; c["alias_control"]=False
    out=assess_telescope_residual(packet(),instrument_profile=SpectrographProfile().to_dict(),observational_controls=c)
    assert out["status"]=="TELESCOPE_CONTROLS_INCOMPLETE"
    assert set(out["missing_controls"])=={"timestamp_or_clock","sampling_alias"}

def test_v26_instrument_candidate_remains_instrument_candidate():
    out=assess_telescope_residual(packet("SYSTEMATIC_OR_INSTRUMENTAL_CANDIDATE"),instrument_profile=SpectrographProfile().to_dict(),observational_controls=controls())
    assert out["status"]=="TELESCOPE_SYSTEMATIC_CANDIDATE"

def test_v26_commitments_forward_exactly():
    p=packet()
    out=assess_telescope_residual(p,instrument_profile=SpectrographProfile().to_dict(),observational_controls=controls())
    assert out["commitments"]==p["commitments"]

def test_v26_unsafe_packet_fails_closed():
    p=packet(); p["policy"]["destructive_denoising"]=True
    try:
        assess_telescope_residual(p,instrument_profile=SpectrographProfile().to_dict(),observational_controls=controls())
    except ValueError:
        pass
    else:
        raise AssertionError("unsafe packet accepted")
