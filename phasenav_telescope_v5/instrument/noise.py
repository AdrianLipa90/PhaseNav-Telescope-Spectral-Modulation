"""Noise-profile definition used by the forward model."""
from phasenav_telescope.instrument import SpectrographProfile

def noise_parameters(profile=None):
    p=profile or SpectrographProfile()
    return {"read_noise_sigma":p.read_noise_sigma,"shot_noise_scale":p.shot_noise_scale,"correlated_noise":p.correlated_noise,"bad_pixel_fraction":p.bad_pixel_fraction,"gain_drift_fraction":p.gain_drift_fraction}
__all__=["noise_parameters"]
