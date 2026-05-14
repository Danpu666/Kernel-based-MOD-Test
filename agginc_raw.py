import numpy as np

try:
    from agginc import agginc
except ImportError:
    from agginc.np import agginc


def agginc_mmd(X, Y, r=None):
    try:
        X = np.asarray(X)
        Y = np.asarray(Y)
        if X.shape[0] < 2 or Y.shape[0] < 2:
            return 'na'
        result = agginc("mmd", X, Y)
        if hasattr(result, 'item'):
            return int(result.item())
        else:
            return int(result)
    except Exception:
        return 'na'
