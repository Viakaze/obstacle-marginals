"""Finite-range sensor law, indexed by [observed bin, predicted bin]."""

import numpy as np


def kernel(scale_bins, uniform_fraction):
    bins = np.arange(121)
    raw = np.exp(-np.abs(bins[:, None] - bins[None, :]) / scale_bins)
    raw /= raw.sum(axis=0, keepdims=True)
    return (1 - uniform_fraction) * raw + uniform_fraction / len(bins)

