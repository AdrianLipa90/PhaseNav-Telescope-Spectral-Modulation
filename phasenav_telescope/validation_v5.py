from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib, json, math
import numpy as np
from .benchmark_v4 import one_trial
from .instrument import SpectrographProfile
from .invariants import KAPPA_INFORMATION

@dataclass(frozen=True)
class ValidationSplit:
    train_seeds: tuple[int,...]
    calibration_seeds: tuple[int,...]
    holdout_seeds: tuple[int,...]
    def validate(self):
        sets=[set(self.train_seeds),set(self.calibration_seeds),set(self.holdout_seeds)]
        if any(not s for s in sets): raise ValueError('all splits must be non-empty')
        if sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2]: raise ValueError('train/calibration/holdout overlap')
        return self

@dataclass(frozen=True)
class V5Config:
    weak_amplitude: float=0.06
    target_alpha: float=0.05
    n_frames: int=128
    n_bands: int=256
    modulation_depth: float=0.35
    duration_s: float=1.0
    profile: SpectrographProfile=SpectrographProfile()
    def validate(self):
        if not (0<self.target_alpha<0.5): raise ValueError('target_alpha must be in (0,0.5)')
        if self.weak_amplitude<=0: raise ValueError('weak_amplitude must be positive')
        if self.n_frames<32 or self.n_bands<144: raise ValueError('insufficient frame/band dimensions')
        self.profile.validate(); return self

def _fit_rss(observation:np.ndarray,basis:np.ndarray,good_mask:np.ndarray|None)->float:
    from .core import continuum_remove
    y=np.asarray(observation,dtype=np.float64); b=np.asarray(basis,dtype=np.float64)
    yd=continuum_remove(y,2); bf=continuum_remove(b.reshape(-1,b.shape[-1]),2).reshape(b.shape)
    yc=yd-yd.mean(axis=0,keepdims=True); bc=bf-bf.mean(axis=1,keepdims=True)
    if good_mask is not None:
        m=np.asarray(good_mask,dtype=bool); yc=yc[:,m]; bc=bc[:,:,m]
    B=bc.reshape(bc.shape[0],-1).T; v=yc.reshape(-1)
    coef=np.linalg.lstsq(B,v,rcond=None)[0]; res=v-B@coef
    return float(res@res)

def _stat(seed:int,weak:float,cfg:V5Config,candidate_transform=None)->float:
    from .benchmark_v4 import _preinstrument
    from .instrument import simulate_instrument, calibrated_dynamic_basis
    pre,t,a,c,_,_=_preinstrument(seed,cfg.n_frames,cfg.n_bands,weak,cfg.modulation_depth,cfg.duration_s)
    obs,meta=simulate_instrument(pre,seed=seed+700000,profile=cfg.profile); good=~meta['bad_pixel_mask']
    # H0 contains the known strong channel. H1 adds only the targeted weak-channel code.
    btrue=calibrated_dynamic_basis(t,c,cfg.modulation_depth,cfg.profile)
    if candidate_transform is None:
        cweak=c[1:2]
    else:
        cweak=np.asarray(candidate_transform(c[1:2]),dtype=np.float64)
    bweak=calibrated_dynamic_basis(t[1:2],cweak,cfg.modulation_depth,cfg.profile)
    rss0=_fit_rss(obs,btrue[0:1],good); rss1=_fit_rss(obs,np.concatenate([btrue[0:1],bweak],axis=0),good)
    # bounded dimensionless profile-improvement statistic; higher means candidate code explains residual structure.
    return float(max(0.0,(rss0-rss1)/max(rss0,np.finfo(np.float64).tiny)))

def score_seeds(seeds,weak,cfg): return np.asarray([_stat(int(s),float(weak),cfg) for s in seeds],dtype=np.float64)

def upper_tail_threshold(values:np.ndarray,alpha:float)->float:
    v=np.sort(np.asarray(values,dtype=np.float64));
    if v.size==0: raise ValueError('empty calibration values')
    # conservative nearest-observation threshold: > threshold is alert
    idx=int(math.ceil((1-alpha)*v.size))-1; idx=max(0,min(v.size-1,idx)); return float(v[idx])

def evaluate_threshold(values:np.ndarray,threshold:float)->dict:
    v=np.asarray(values,dtype=np.float64); flags=v>float(threshold)
    p=float(np.mean(flags)) if v.size else float('nan')
    se=math.sqrt(max(p*(1-p)/max(v.size,1),0.0)) if v.size else float('nan')
    return {'n':int(v.size),'alert_count':int(flags.sum()),'rate':p,'ci95_normal':[max(0.0,p-1.96*se),min(1.0,p+1.96*se)]}

def run_blind_gate(split:ValidationSplit,cfg:V5Config)->dict:
    split.validate(); cfg.validate()
    # train is retained for architecture diagnostics only; threshold is chosen on separate calibration nulls.
    train_null=score_seeds(split.train_seeds,0.0,cfg)
    cal_null=score_seeds(split.calibration_seeds,0.0,cfg)
    threshold=upper_tail_threshold(cal_null,cfg.target_alpha)
    hold_null=score_seeds(split.holdout_seeds,0.0,cfg)
    hold_pos=score_seeds(split.holdout_seeds,cfg.weak_amplitude,cfg)
    null_eval=evaluate_threshold(hold_null,threshold); pos_eval=evaluate_threshold(hold_pos,threshold)
    # empirical p-value for median positive score under calibration null.
    med=float(np.median(hold_pos)); p_emp=float((1+np.sum(cal_null>=med))/(1+cal_null.size))
    # finite-sample tolerance rather than pretending exact alpha equality.
    n=len(split.holdout_seeds); tol=max(0.03,2.0*math.sqrt(cfg.target_alpha*(1-cfg.target_alpha)/n))
    criteria={
      'split_disjoint':True,
      'threshold_frozen_before_holdout':True,
      'holdout_fpr_within_tolerance':null_eval['rate']<=cfg.target_alpha+tol,
      'holdout_tpr_gt_fpr':pos_eval['rate']>null_eval['rate'],
      'holdout_tpr_ge_0_50':pos_eval['rate']>=0.50,
    }
    return {
      'schema':'PHASENAV_TELESCOPE_BLIND_HOLDOUT_GATE_V5','claim_level':'synthetic_injection_validation_not_real_detection',
      'kappa_information':KAPPA_INFORMATION,'config':{**asdict(cfg),'profile':cfg.profile.to_dict()},
      'split':asdict(split),'threshold':threshold,'threshold_source':'calibration_null_only','target_alpha':cfg.target_alpha,'finite_sample_tolerance':tol,
      'train_null_summary':{'mean':float(train_null.mean()),'std':float(train_null.std()),'n':int(train_null.size)},
      'calibration_null_summary':{'mean':float(cal_null.mean()),'std':float(cal_null.std()),'n':int(cal_null.size)},
      'holdout_null':null_eval,'holdout_positive':pos_eval,'median_positive_empirical_p_under_calibration_null':p_emp,
      'criteria':criteria,'verdict':'PASS_BLIND_SYNTHETIC_HOLDOUT' if all(criteria.values()) else 'FAIL_BLIND_SYNTHETIC_HOLDOUT',
      'protocol_facts':['threshold is fixed using calibration nulls before holdout scoring','holdout positives are synthetic injections']
    }

def phase_shift_null(codes:np.ndarray,shift:int=7)->np.ndarray:
    c=np.asarray(codes,dtype=np.float64)
    if c.ndim!=3: raise ValueError('codes must be source x time x band')
    return np.roll(c,int(shift),axis=1)

def time_reverse_null(codes:np.ndarray)->np.ndarray:
    c=np.asarray(codes,dtype=np.float64)
    if c.ndim!=3: raise ValueError('codes must be source x time x band')
    return c[:,::-1,:].copy()

def source_permutation_null(codes:np.ndarray)->np.ndarray:
    c=np.asarray(codes,dtype=np.float64)
    if c.ndim!=3 or c.shape[0]<2: raise ValueError('need >=2 source codes')
    idx=np.roll(np.arange(c.shape[0]),1); return c[idx].copy()

def geometry_preserving_sign_null(codes:np.ndarray)->np.ndarray:
    c=np.asarray(codes,dtype=np.float64)
    if c.ndim!=3: raise ValueError('codes must be 3D')
    signs=np.where((np.arange(c.shape[1])%2)==0,1.0,-1.0)
    return c*signs[None,:,None]

def sha256_file(path:str|Path)->str:
    h=hashlib.sha256();
    with Path(path).open('rb') as f:
      for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def provenance_packet(files:list[str|Path],result:dict)->dict:
    rows=[{'path':str(Path(p).name),'sha256':sha256_file(p)} for p in files]
    base={'schema':'PHASENAV_TELESCOPE_PROVENANCE_V5','files':rows,'result_schema':result.get('schema'),'result_verdict':result.get('verdict'),'kappa_information':KAPPA_INFORMATION}
    raw=json.dumps(base,sort_keys=True,separators=(',',':')).encode(); base['packet_sha256']=hashlib.sha256(raw).hexdigest(); return base


def run_null_transform_bank(seed:int,cfg:V5Config,threshold:float)->dict:
    transforms={
      'correct_code':None,
      'phase_shift_7':lambda x:phase_shift_null(x,7),
      'phase_shift_19':lambda x:phase_shift_null(x,19),
      'time_reverse':time_reverse_null,
      'geometry_sign':geometry_preserving_sign_null,
    }
    rows=[]
    for name,fn in transforms.items():
        score=_stat(seed,cfg.weak_amplitude,cfg,candidate_transform=fn)
        rows.append({'null_id':name,'profile_improvement':score,'alert':bool(score>threshold),'is_control':name!='correct_code'})
    return {'schema':'PHASENAV_TELESCOPE_NULL_TRANSFORM_BANK_V5','seed':seed,'threshold':threshold,'rows':rows,'boundary':'weak-code receiver mismatch diagnostics with strong nuisance channel fixed to its correct basis'}

def injection_recovery_curve(background:np.ndarray,template:np.ndarray,code:np.ndarray,amplitudes,*,profile:SpectrographProfile|None=None,modulation_depth:float=0.35,good_mask=None,variance=None,threshold:float|None=None)->dict:
    from .instrument import calibrated_dynamic_basis, estimate_dynamic_amplitudes
    from .reconstruction_v5 import estimate_dynamic_amplitudes_gls
    pr=profile or SpectrographProfile(); y=np.asarray(background,dtype=np.float64); t=np.asarray(template,dtype=np.float64).reshape(1,-1); c=np.asarray(code,dtype=np.float64)
    if y.ndim!=2 or c.shape!=(1,y.shape[0],y.shape[1]) or t.shape[1]!=y.shape[1]: raise ValueError('injection shapes mismatch')
    basis=calibrated_dynamic_basis(t,c,modulation_depth,pr); rows=[]
    for amp in amplitudes:
        injected=y+float(amp)*basis[0]
        if variance is None: est=estimate_dynamic_amplitudes(injected,basis,good_mask)
        else: est=estimate_dynamic_amplitudes_gls(injected,basis,variance,good_mask)
        score=float(est[0]); rows.append({'injected_amplitude':float(amp),'recovered_amplitude':score,'abs_error':abs(score-float(amp)),'detected':None if threshold is None else bool(score>threshold)})
    return {'schema':'PHASENAV_TELESCOPE_INJECTION_RECOVERY_CURVE_V5','rows':rows,'threshold':threshold,'claim_level':'software_injection_recovery_only'}
