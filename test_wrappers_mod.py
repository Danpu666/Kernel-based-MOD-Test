"""Test wrappers for MOD methods."""
import numpy as np

from MOD import MODboot
from MOD_fuse_raw import mod_fuse_raw


def test_MODboot(X, Y, seed, kernel="gaussian"):
    """MODboot test using bootstrap"""
    try:
        np.random.seed(seed)
        res = MODboot(X, Y, kernel=kernel, alpha=0.05, B=500, seed=seed)
        return int(res["reject_null"])
    except:
        return 'na'


def test_MOD_fuse_raw(X, Y, seed, kernel="gaussian"):
    """MOD-FUSE (raw) wrapper."""
    try:
        np.random.seed(seed)
        kernels = (kernel,)
        result = mod_fuse_raw(
            X, Y, kernels=kernels, number_bandwidths=10, B=500,
            alpha=0.05, lambda_multiplier=1.0, seed=seed
        )
        return int(result["reject"])
    except:
        return 'na'
