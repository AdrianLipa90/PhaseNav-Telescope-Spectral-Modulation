"""Core validation metrics."""
def rates(*,tp,fn,fp,tn):
    tpr=tp/(tp+fn) if tp+fn else float("nan")
    fpr=fp/(fp+tn) if fp+tn else float("nan")
    return {"tpr":tpr,"fpr":fpr,"specificity":1-fpr if fpr==fpr else fpr}
__all__=["rates"]
