"""External tests in original units. No status or timing is inferred from residuals."""
import numpy as np


def absolute_kkt(model, point, tol=1e-4):
    q, c, a, b, e, lo, hi, k = model
    x = np.asarray(point["x"])
    y = np.asarray(point["lambda"])
    if (x.shape != lo.shape or y.shape != b.shape or
            not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Invalid point")
    slack = a @ x - b
    grad = q @ x + c + a.T @ y
    def norm(v):
        return float(np.max(np.abs(v), initial=0.))
    primal = max(norm(slack[:e]), norm(np.minimum(slack[e:], 0)),
                 norm(x - np.clip(x, lo, hi)))
    projected = norm(x - np.clip(x - grad, lo, hi))
    sign = norm(np.maximum(y[e:], 0))
    comp = norm(np.minimum(np.maximum(0., -y[e:]), np.maximum(0., slack[e:])))
    product = norm(y[e:] * slack[e:])
    interior = (x > lo + tol) & (x < hi - tol)
    if not np.isfinite([primal, projected, sign, comp, product]).all():
        raise ValueError("Non-finite residual")
    return dict(abs_primal=primal, abs_projected=projected, abs_sign=sign, abs_comp=comp,
                max_product=product, free_gradient=norm(grad[interior]),
                absolute_ok=max(primal, projected, sign, comp) <= tol,
                absolute_product_ok=max(primal, projected, sign, product) <= tol,
                objective_check=float(k + x @ (c + 0.5 * (q @ x))))
