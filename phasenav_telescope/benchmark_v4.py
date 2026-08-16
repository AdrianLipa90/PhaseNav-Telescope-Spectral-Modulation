from __future__ import annotations
import json
import numpy as np
from .core import continuum_remove
from .invariants import KAPPA_INFORMATION
from .modulation import mix_coded_sources, demodulate_coded_sources, estimate_template_amplitudes
from .synthetic import overlapping_templates
from .unified_modulation import unified_modulation_codes
from .instrument import SpectrographProfile, simulate_instrument, calibrated_templates, calibrated_dynamic_basis, estimate_dynamic_amplitudes

def _preinstrument(seed:int,n_frames:int,n_bands:int,weak:float,depth:float,duration_s:float):
    rng=np.random.default_rng(seed); t=overlapping_templates(n_bands); a=np.array([1.0,weak],dtype=np.float64); c,p,f=unified_modulation_codes(2,n_frames,n_bands,duration_s=duration_s); sig=mix_coded_sources(t,a,c,modulation_depth=depth); u=np.linspace(-1,1,n_bands); cc=rng.normal(0.0,[0.42,0.20,0.12],size=(n_frames,3)); continuum=cc[:,0,None]+cc[:,1,None]*u+cc[:,2,None]*u*u; return sig+continuum,t,a,c,p,f

def _static_amp(obs,templates,good):
    yd=continuum_remove(obs,2); td=continuum_remove(templates,2); v=yd.mean(axis=0); m=np.asarray(good,dtype=bool); T=td[:,m]; vv=v[m]; g=T@T.T; return np.linalg.solve(g,T@vv)

def one_trial(seed:int,*,profile:SpectrographProfile,weak:float=0.06,n_frames:int=192,n_bands:int=256,depth:float=0.35,duration_s:float=1.0):
    pre,t,a,c,_,_=_preinstrument(seed,n_frames,n_bands,weak,depth,duration_s); obs,meta=simulate_instrument(pre,seed=seed+700000,profile=profile); good=~meta['bad_pixel_mask']; ct=calibrated_templates(t,profile); base=_static_amp(obs,ct,good); basis=calibrated_dynamic_basis(t,c,depth,profile); aware=estimate_dynamic_amplitudes(obs,basis,good); rec=demodulate_coded_sources(obs,c,modulation_depth=depth,detrend_degree=2); naive=estimate_template_amplitudes(rec,ct,detrend_degree=2); return a,base,naive,aware,meta

def instrument_gate(*,seed:int=1234,n_trials:int=160,n_null:int=160,weak:float=0.06,n_frames:int=192,n_bands:int=256,depth:float=0.35,duration_s:float=1.0,profile:SpectrographProfile|None=None):
    pr=profile or SpectrographProfile(); pr.validate(); base=[]; naive=[]; aware=[]
    for i in range(n_trials):
        _,b,n,w,_=one_trial(seed+i,profile=pr,weak=weak,n_frames=n_frames,n_bands=n_bands,depth=depth,duration_s=duration_s); base.append(b); naive.append(n); aware.append(w)
    base=np.asarray(base); naive=np.asarray(naive); aware=np.asarray(aware); base0=[]; naive0=[]; aware0=[]
    for i in range(n_null):
        _,b,n,w,_=one_trial(seed+100000+i,profile=pr,weak=0.0,n_frames=n_frames,n_bands=n_bands,depth=depth,duration_s=duration_s); base0.append(b); naive0.append(n); aware0.append(w)
    base0=np.asarray(base0); naive0=np.asarray(naive0); aware0=np.asarray(aware0)
    def rmse(x,j,truth): return float(np.sqrt(np.mean((x[:,j]-truth)**2)))
    rb=rmse(base,1,weak); rn=rmse(naive,1,weak); rw=rmse(aware,1,weak); cb=float(np.mean(np.abs(base0[:,1]))); cn=float(np.mean(np.abs(naive0[:,1]))); cw=float(np.mean(np.abs(aware0[:,1]))); sb=rmse(base,0,1.0); sn=rmse(naive,0,1.0); sw=rmse(aware,0,1.0)
    out={'schema':'PHASENAV_TELESCOPE_INSTRUMENT_GATE_V4','seed':seed,'n_trials':n_trials,'n_null':n_null,'weak_to_strong_ratio':weak,'modulation_depth':depth,'kappa_information':KAPPA_INFORMATION,'instrument_profile':pr.to_dict(),'weak_rmse':{'static_calibrated':rb,'naive_v3_receiver':rn,'instrument_aware_v4':rw,'gain_vs_static':rb/rw,'gain_vs_naive':rn/rw},'strong_rmse':{'static_calibrated':sb,'naive_v3_receiver':sn,'instrument_aware_v4':sw},'null_crosstalk_mean_abs':{'static_calibrated':cb,'naive_v3_receiver':cn,'instrument_aware_v4':cw,'reduction_vs_static':cb/cw,'reduction_vs_naive':cn/cw},'weak_bias':{'static':float(np.mean(base[:,1]-weak)),'naive':float(np.mean(naive[:,1]-weak)),'aware':float(np.mean(aware[:,1]-weak))}}
    out['criteria']={'aware_beats_static_weak_rmse':rw<rb,'aware_beats_naive_weak_rmse':rw<rn,'gain_vs_static_gt_1_15':rb/rw>1.15,'aware_crosstalk_below_static':cw<cb}; out['verdict']='PASS_INSTRUMENT_AWARE_GATE' if all(out['criteria'].values()) else 'FAIL_INSTRUMENT_AWARE_GATE'; return out

def multi_seed(seeds=(1234,2026,31415,27182,424242),**kwargs):
    rows=[instrument_gate(seed=s,n_trials=80,n_null=80,**kwargs) for s in seeds]; gains=[r['weak_rmse']['gain_vs_static'] for r in rows]; xt=[r['null_crosstalk_mean_abs']['reduction_vs_static'] for r in rows]; return {'schema':'PHASENAV_TELESCOPE_INSTRUMENT_MULTI_SEED_V4','rows':rows,'all_pass':all(r['verdict'].startswith('PASS') for r in rows),'mean_gain_vs_static':float(np.mean(gains)),'min_gain_vs_static':float(np.min(gains)),'mean_crosstalk_reduction':float(np.mean(xt))}

def stress_sweep(seed:int=9000):
    rows=[]; q=0
    for jitter in (0.05,0.18,0.35,0.60):
      for lsf in (0.7,1.15,1.8):
        pr=SpectrographProfile(lsf_sigma_px=lsf,wavelength_jitter_sigma_px=jitter); r=instrument_gate(seed=seed+q*1000,n_trials=50,n_null=50,profile=pr); q+=1; rows.append({'lsf_sigma_px':lsf,'jitter_sigma_px':jitter,'verdict':r['verdict'],'gain_vs_static':r['weak_rmse']['gain_vs_static'],'gain_vs_naive':r['weak_rmse']['gain_vs_naive'],'crosstalk_reduction':r['null_crosstalk_mean_abs']['reduction_vs_static']})
    return {'schema':'PHASENAV_TELESCOPE_INSTRUMENT_STRESS_SWEEP_V4','rows':rows,'pass_count':sum(x['verdict'].startswith('PASS') for x in rows),'total':len(rows)}

def main(): print(json.dumps(instrument_gate(),indent=2,sort_keys=True))
if __name__=='__main__': main()
