from __future__ import annotations
import numpy as np
from .core import SpectralInputError
from .modulation import phase36_trajectories, phase36_modulation_codes, mix_coded_sources

def gaussian_absorption_template(n_bands:int=256,*,center:float|None=None,width:float=5.0)->np.ndarray:
    if n_bands<144 or width<=0: raise SpectralInputError("invalid synthetic template dimensions")
    x=np.arange(n_bands,dtype=np.float64); c=0.5*(n_bands-1) if center is None else float(center)
    return -np.exp(-0.5*((x-c)/width)**2)

def overlapping_templates(n_bands:int=256)->np.ndarray:
    c=0.5*(n_bands-1)
    return np.stack([gaussian_absorption_template(n_bands,center=c-0.75,width=5.2),gaussian_absorption_template(n_bands,center=c+0.75,width=5.0)])

def make_coded_observation(*,seed:int=1234,n_frames:int=96,n_bands:int=256,strong_amplitude:float=1.0,weak_amplitude:float=0.06,noise_sigma:float=0.30,correlated_noise:float=0.35,modulation_depth:float=0.35)->tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    rng=np.random.default_rng(seed); templates=overlapping_templates(n_bands); amps=np.array([strong_amplitude,weak_amplitude],dtype=np.float64)
    phases=phase36_trajectories(2,n_frames); codes=phase36_modulation_codes(phases,n_bands)
    signal=mix_coded_sources(templates,amps,codes,modulation_depth=modulation_depth)
    u=np.linspace(-1.0,1.0,n_bands,dtype=np.float64)
    coeff=rng.normal(0.0,[0.50,0.25,0.15],size=(n_frames,3))
    continuum=coeff[:,0,None]+coeff[:,1,None]*u+coeff[:,2,None]*(u*u)
    white=rng.normal(0.0,noise_sigma,size=(n_frames,n_bands))
    corr=0.50*np.roll(white,1,axis=1)+0.30*white+0.20*np.roll(white,-1,axis=1)
    noise=(1.0-correlated_noise)*white+correlated_noise*corr
    return signal+continuum+noise,templates,amps,codes,phases


def make_unified_coded_observation(*,seed:int=1234,n_frames:int=192,n_bands:int=256,strong_amplitude:float=1.0,weak_amplitude:float=0.06,noise_sigma:float=0.30,correlated_noise:float=0.35,modulation_depth:float=0.35,duration_s:float=1.0):
    from .unified_modulation import unified_modulation_codes
    rng=np.random.default_rng(seed)
    templates=overlapping_templates(n_bands)
    amps=np.array([strong_amplitude,weak_amplitude],dtype=np.float64)
    codes,phases,field=unified_modulation_codes(2,n_frames,n_bands,duration_s=duration_s)
    signal=mix_coded_sources(templates,amps,codes,modulation_depth=modulation_depth)
    u=np.linspace(-1.0,1.0,n_bands,dtype=np.float64)
    coeff=rng.normal(0.0,[0.50,0.25,0.15],size=(n_frames,3))
    continuum=coeff[:,0,None]+coeff[:,1,None]*u+coeff[:,2,None]*(u*u)
    white=rng.normal(0.0,noise_sigma,size=(n_frames,n_bands))
    corr=0.50*np.roll(white,1,axis=1)+0.30*white+0.20*np.roll(white,-1,axis=1)
    noise=(1.0-correlated_noise)*white+correlated_noise*corr
    return signal+continuum+noise,templates,amps,codes,phases,field
