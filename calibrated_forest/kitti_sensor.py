"""Finite-range sensor law, indexed by [observed bin, predicted bin]."""

import numpy as np


def kernel(scale_bins, uniform_fraction):
    bins = np.arange(121)
    raw = np.exp(-np.abs(bins[:, None] - bins[None, :]) / scale_bins)
    raw /= raw.sum(axis=0, keepdims=True)
    return (1 - uniform_fraction) * raw + uniform_fraction / len(bins)


def likelihood(range_kernel, observed, far_bin, bg_bin, p_ignore_old):
    mapped = range_kernel[observed, np.minimum(far_bin, bg_bin)]
    far = range_kernel[observed, far_bin]
    return (1 - p_ignore_old) * mapped + p_ignore_old * far
