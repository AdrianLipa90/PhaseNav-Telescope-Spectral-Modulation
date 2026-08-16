from __future__ import annotations
import json,time
from pathlib import Path
import numpy as np
from .synthetic import make_coded_observation
from .modulation import demodulate_coded_sources,estimate_template_amplitudes,static_spectral_unmix,code_cross_correlation

def _one(seed:int,weak:float,**kw):
    obs,t,a,c,p=make_coded_observation(seed=seed,weak_amplitude=weak,**kw)
    s=static_spectral_unmix(obs,t)
    rec=demodulate_coded_sources(obs,c,modulation_depth=kw.get("modulation_depth",0.35))
    d=estimate_template_amplitudes(rec,t)
    return s,d,c,p

def run_benchmark(*,seed:int=1234,n_trials:int=200,n_null:int=200,n_frames:int=96,n_bands:int=256,weak_amplitude:float=0.06,modulation_depth:float=0.35,noise_sigma:float=0.30,correlated_noise:float=0.35)->dict:
    common=dict(n_frames=n_frames,n_bands=n_bands,modulation_depth=modulation_depth,noise_sigma=noise_sigma,correlated_noise=correlated_noise)
    st=[]; dm=[]; t0=time.perf_counter(); first_codes=None
    for i in range(n_trials):
        s,d,c,_=_one(seed+i,weak_amplitude,**common); st.append(s); dm.append(d); first_codes=c if first_codes is None else first_codes
    elapsed=time.perf_counter()-t0
    st=np.asarray(st); dm=np.asarray(dm); truth=np.array([1.0,weak_amplitude])
    st0=[]; dm0=[]
    for i in range(n_null):
        s,d,_,_=_one(seed+100000+i,0.0,**common); st0.append(s); dm0.append(d)
    st0=np.asarray(st0); dm0=np.asarray(dm0)
    weak_rmse_static=float(np.sqrt(np.mean((st[:,1]-truth[1])**2))); weak_rmse_demod=float(np.sqrt(np.mean((dm[:,1]-truth[1])**2)))
    cross_static=float(np.mean(np.abs(st0[:,1]))); cross_demod=float(np.mean(np.abs(dm0[:,1])))
    corr=code_cross_correlation(first_codes); off=corr[~np.eye(corr.shape[0],dtype=bool)]
    result={"schema":"PHASENAV_TELESCOPE_SPECTRAL_MODULATION_BENCHMARK_V2","seed":seed,"n_trials":n_trials,"n_null":n_null,"n_frames":n_frames,"n_bands":n_bands,"strong_amplitude":1.0,"weak_amplitude":weak_amplitude,"weak_to_strong_ratio":weak_amplitude,"modulation_depth":modulation_depth,"noise_sigma":noise_sigma,"correlated_noise":correlated_noise,"weak_rmse":{"static_spectral_unmix":weak_rmse_static,"phasenav_sync_demod":weak_rmse_demod,"separation_gain":weak_rmse_static/weak_rmse_demod},"weak_bias":{"static_spectral_unmix":float(np.mean(st[:,1]-truth[1])),"phasenav_sync_demod":float(np.mean(dm[:,1]-truth[1]))},"strong_rmse":{"static_spectral_unmix":float(np.sqrt(np.mean((st[:,0]-1.0)**2))),"phasenav_sync_demod":float(np.sqrt(np.mean((dm[:,0]-1.0)**2)))},"null_crosstalk_mean_abs":{"static_spectral_unmix":cross_static,"phasenav_sync_demod":cross_demod,"reduction_factor":cross_static/cross_demod},"code_max_abs_cross_correlation":float(np.max(np.abs(off))) if off.size else 0.0,"elapsed_signal_trials_s":elapsed}
    criteria={"code_crosscorr_lt_1e-10":result["code_max_abs_cross_correlation"]<1e-10,"weak_rmse_improves":weak_rmse_demod<weak_rmse_static,"separation_gain_gt_1_2":weak_rmse_static/weak_rmse_demod>1.2,"null_crosstalk_improves":cross_demod<cross_static,"null_crosstalk_reduction_gt_1_2":cross_static/cross_demod>1.2}
    result["criteria"]=criteria; result["verdict"]="PASS_SYNTHETIC_SEPARATION_GATE" if all(criteria.values()) else "FAIL_SYNTHETIC_SEPARATION_GATE"
    result["scientific_boundary"]="Synthetic coded-mixture separation only; no claim of telescope/EO instrument improvement without calibrated real-data validation."
    return result

def main():
    r=run_benchmark(); print(json.dumps(r,indent=2,sort_keys=True))
if __name__=="__main__": main()
