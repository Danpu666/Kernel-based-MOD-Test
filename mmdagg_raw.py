import numpy as np

def _load_mmdagg():
    """
    Lazily import mmdagg backend.

    Prefer JAX backend first for speed; fall back to NumPy if needed.
    """
    try:
        from mmdagg.jax import mmdagg as _mmdagg
        return _mmdagg
    except Exception:
        try:
            from mmdagg.np import mmdagg as _mmdagg
            return _mmdagg
        except Exception as e:
            raise ImportError("mmdagg package not found") from e


def mmdagg_test(X, Y, r=None, kernel="gaussian", B1=500, B2=500, B3=50):
    """
    Wrapper around the `mmdagg` package.

    Notes
    - `kernel` is a user-facing switch ("gaussian" / "laplace").
    """
    try:
        mmdagg = _load_mmdagg()
        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.shape[0] < 2 or Y.shape[0] < 2:
            return "na"

        kernel = str(kernel).lower()
        if kernel not in {"gaussian", "laplace"}:
            return "na"

        result = mmdagg(X, Y, kernel=kernel, seed=r, B1=int(B1), B2=int(B2), B3=int(B3))

        if hasattr(result, "item"):
            return int(result.item())
        return int(result)
    except Exception:
        return "na"
