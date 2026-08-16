"""Detector-quality gates derived from holdout outcomes."""
def quality_gate(*,fpr,tpr,target_alpha=0.05,tolerance=0.031,min_tpr=0.5):
    return {"fpr_within_tolerance":bool(fpr<=target_alpha+tolerance),"tpr_ge_minimum":bool(tpr>=min_tpr),"tpr_gt_fpr":bool(tpr>fpr)}
__all__=["quality_gate"]
