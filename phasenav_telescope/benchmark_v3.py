from __future__ import annotations
import json
import numpy as np
from .core import continuum_remove
from .invariants import KAPPA_INFORMATION
from .modulation import code_cross_correlation, demodulate_coded_sources, estimate_template_amplitudes, mix_coded_sources, static_spectral_unmix
from .synthetic import make_unified_coded_observation
from .unified_modulation import unified_modulation_codes

def _auc(pos:np.ndarray,neg:np.ndarray)->float:
    p=np.asarray(pos,dtype=np.float64).reshape(-1,1); n=np.asarray(neg,dtype=np.float64).reshape(1,-1)
    return float(np.mean(p>n)+0.5*np.mean(p==n))

def code_orthogonality_gate(*,n_sources:int=4,n_frames:int=192,n_bands:int=256,duration_s:float=1.0)->dict:
    codes,phases,_=unified_modulation_codes(n_sources,n_frames,n_bands,duration_s=duration_s); corr=code_cross_correlation(codes)
    mask=~np.eye(n_sources,dtype=bool); off=np.abs(corr[mask]); gram=np.einsum('stb,rtb->bsr',codes,codes,optimize=True); cond=np.linalg.cond(gram)
    result={'schema':'PHASENAV_TELESCOPE_CODE_ORTHOGONALITY_GATE_V3','n_sources':n_sources,'n_frames':n_frames,'n_bands':n_bands,'kappa_information':KAPPA_INFORMATION,'max_abs_cross_correlation':float(off.max()) if off.size else 0.0,'mean_abs_cross_correlation':float(off.mean()) if off.size else 0.0,'max_per_band_gram_condition':float(np.max(cond)),'phase_shape':list(phases.shape)}
    result['criteria']={'max_crosscorr_lt_0_10':result['max_abs_cross_correlation']<0.10,'gram_condition_lt_1e4':result['max_per_band_gram_condition']<1e4}; result['verdict']='PASS_STRUCTURAL_CODE_GATE' if all(result['criteria'].values()) else 'FAIL_STRUCTURAL_CODE_GATE'; return result

def separation_gate(*,seed:int=1234,n_trials:int=200,n_null:int=200,n_frames:int=192,n_bands:int=256,weak_amplitude:float=0.06,modulation_depth:float=0.35,noise_sigma:float=0.30,correlated_noise:float=0.35,duration_s:float=1.0)->dict:
    common=dict(n_frames=n_frames,n_bands=n_bands,modulation_depth=modulation_depth,noise_sigma=noise_sigma,correlated_noise=correlated_noise,duration_s=duration_s); st=[]; dm=[]; first_codes=None
    for i in range(n_trials):
        obs,t,_,c,_,_=make_unified_coded_observation(seed=seed+i,weak_amplitude=weak_amplitude,**common); st.append(static_spectral_unmix(obs,t)); rec=demodulate_coded_sources(obs,c,modulation_depth=modulation_depth,detrend_degree=2); dm.append(estimate_template_amplitudes(rec,t,detrend_degree=2)); first_codes=c if first_codes is None else first_codes
    st=np.asarray(st); dm=np.asarray(dm); truth=np.array([1.0,weak_amplitude],dtype=np.float64); st0=[]; dm0=[]
    for i in range(n_null):
        obs,t,_,c,_,_=make_unified_coded_observation(seed=seed+100000+i,weak_amplitude=0.0,**common); st0.append(static_spectral_unmix(obs,t)); rec=demodulate_coded_sources(obs,c,modulation_depth=modulation_depth,detrend_degree=2); dm0.append(estimate_template_amplitudes(rec,t,detrend_degree=2))
    st0=np.asarray(st0); dm0=np.asarray(dm0); wrs=float(np.sqrt(np.mean((st[:,1]-truth[1])**2))); wrd=float(np.sqrt(np.mean((dm[:,1]-truth[1])**2))); cs=float(np.mean(np.abs(st0[:,1]))); cd=float(np.mean(np.abs(dm0[:,1]))); sr_s=float(np.sqrt(np.mean((st[:,0]-1.0)**2))); sr_d=float(np.sqrt(np.mean((dm[:,0]-1.0)**2))); corr=code_cross_correlation(first_codes); off=corr[~np.eye(corr.shape[0],dtype=bool)]
    result={'schema':'PHASENAV_TELESCOPE_SOURCE_SEPARATION_GATE_V3','seed':seed,'n_trials':n_trials,'n_null':n_null,'n_frames':n_frames,'n_bands':n_bands,'weak_to_strong_ratio':weak_amplitude,'modulation_depth':modulation_depth,'noise_sigma':noise_sigma,'correlated_noise':correlated_noise,'kappa_information':KAPPA_INFORMATION,'weak_rmse':{'static_spectral_unmix':wrs,'unified_phasenav_demod':wrd,'gain':wrs/wrd},'strong_rmse':{'static_spectral_unmix':sr_s,'unified_phasenav_demod':sr_d,'ratio_demod_over_static':sr_d/sr_s},'null_crosstalk_mean_abs':{'static_spectral_unmix':cs,'unified_phasenav_demod':cd,'reduction_factor':cs/cd},'weak_bias':{'static':float(np.mean(st[:,1]-truth[1])),'demod':float(np.mean(dm[:,1]-truth[1]))},'code_max_abs_cross_correlation':float(np.max(np.abs(off))) if off.size else 0.0}
    result['criteria']={'weak_rmse_improves':wrd<wrs,'weak_gain_gt_1_2':wrs/wrd>1.2,'null_crosstalk_improves':cd<cs,'null_crosstalk_reduction_gt_1_2':cs/cd>1.2}; result['verdict']='PASS_SOURCE_SEPARATION_GATE' if all(result['criteria'].values()) else 'FAIL_SOURCE_SEPARATION_GATE'; return result

def _dynamic_signature_score(obs,codes,modulation_depth):
    yd=continuum_remove(obs,2); yc=yd-yd.mean(axis=0,keepdims=True); rec=demodulate_coded_sources(obs,codes,modulation_depth=modulation_depth,detrend_degree=2); fit=modulation_depth*np.einsum('sb,stb->tb',rec,codes,optimize=True); sst=float(np.sum(yc*yc)); return 0.0 if not np.isfinite(sst) or sst<=0 else float(1.0-np.sum((yc-fit)**2)/sst)

def _uncoded_null_from_coded(seed:int,**kwargs):
    obs,t,a,c,_,_=make_unified_coded_observation(seed=seed,**kwargs); coded=mix_coded_sources(t,a,c,modulation_depth=kwargs.get('modulation_depth',0.35)); static=np.einsum('s,sb->b',a,t,optimize=True)[None,:]; return obs-coded+static,c

def signature_null_gate(*,seed:int=1234,n_signal:int=160,n_null:int=160,n_frames:int=192,n_bands:int=256,weak_amplitude:float=0.06,modulation_depth:float=0.35,noise_sigma:float=0.30,correlated_noise:float=0.35,duration_s:float=1.0)->dict:
    common=dict(n_frames=n_frames,n_bands=n_bands,weak_amplitude=weak_amplitude,modulation_depth=modulation_depth,noise_sigma=noise_sigma,correlated_noise=correlated_noise,duration_s=duration_s); pos=[]; neg=[]
    for i in range(n_signal):
        obs,_,_,c,_,_=make_unified_coded_observation(seed=seed+i,**common); pos.append(_dynamic_signature_score(obs,c,modulation_depth))
    for i in range(n_null):
        obs,c=_uncoded_null_from_coded(seed+200000+i,**common); neg.append(_dynamic_signature_score(obs,c,modulation_depth))
    pos=np.asarray(pos); neg=np.asarray(neg); auc=_auc(pos,neg); result={'schema':'PHASENAV_TELESCOPE_SIGNATURE_NULL_GATE_V3','seed':seed,'n_signal':n_signal,'n_null':n_null,'signal_score_mean':float(pos.mean()),'signal_score_p05':float(np.quantile(pos,0.05)),'null_score_mean':float(neg.mean()),'null_score_p95':float(np.quantile(neg,0.95)),'auc_known_code_vs_uncoded_null':auc,'kappa_information':KAPPA_INFORMATION,'test_mode':'known_code_vs_uncoded_null'}; result['criteria']={'auc_gt_0_90':auc>0.90,'signal_p05_gt_null_p95':result['signal_score_p05']>result['null_score_p95']}; result['verdict']='PASS_NULL_SIGNATURE_GATE' if all(result['criteria'].values()) else 'FAIL_NULL_SIGNATURE_GATE'; return result

def run_all(**kwargs):
    orth=code_orthogonality_gate(n_frames=kwargs.get('n_frames',192),n_bands=kwargs.get('n_bands',256)); sep=separation_gate(**kwargs); sig=signature_null_gate(seed=kwargs.get('seed',1234),n_frames=kwargs.get('n_frames',192),n_bands=kwargs.get('n_bands',256),weak_amplitude=kwargs.get('weak_amplitude',0.06),modulation_depth=kwargs.get('modulation_depth',0.35),noise_sigma=kwargs.get('noise_sigma',0.30),correlated_noise=kwargs.get('correlated_noise',0.35),duration_s=kwargs.get('duration_s',1.0)); result={'schema':'PHASENAV_TELESCOPE_UNIFIED_MODULATION_VALIDATION_V3','kappa_information':KAPPA_INFORMATION,'code_orthogonality':orth,'source_separation':sep,'signature_null':sig}; result['verdict']='PASS_SYNTHETIC_UNIFIED_MODULATION_V3' if all(x['verdict'].startswith('PASS') for x in (orth,sep,sig)) else 'FAIL_SYNTHETIC_UNIFIED_MODULATION_V3'; result['data_mode']='synthetic_operator_code_validation'; return result

def main(): print(json.dumps(run_all(),indent=2,sort_keys=True))
if __name__=='__main__': main()
