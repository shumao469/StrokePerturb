"""Response diagnostics for aligned observed and predicted RNA changes."""
import numpy as np


def response_diagnostics(truth, prediction, source, target, genes):
    """Report paired RMS ratios and cosine after excluding each target gene.

    Inputs are population-by-gene changes on the same ordered gene axis.
    Cosine is undefined for zero vectors. Ratios retain zero predictions.
    """
    from strokeperturb.calibration import validate_axes, matrix, own_mask

    source, target, genes = validate_axes(source, target, genes)
    shape = (len(source), len(genes))
    y = matrix(truth, shape, "truth")
    p = matrix(prediction, shape, "prediction")
    _, valid = own_mask(target, genes)
    y, p = np.where(valid, y, 0), np.where(valid, p, 0)
    yn = np.linalg.norm(y, axis=1)
    pn = np.linalg.norm(p, axis=1)
    ratio = np.divide(pn * 100, yn, out=np.full_like(yn, np.nan), where=yn > 0)
    cosine = np.divide((y * p).sum(axis=1), yn * pn,
                       out=np.full_like(yn, np.nan), where=(yn * pn) > 0)
    def median(a):
        finite = a[np.isfinite(a)]
        return float(np.median(finite)) if len(finite) else None
    return dict(populations=len(y), median_rms_ratio_percent=median(ratio),
                median_cosine=median(cosine),
                defined_cosine_rows=int(np.isfinite(cosine).sum()),
                zero_prediction_rows=int((pn == 0).sum()))
