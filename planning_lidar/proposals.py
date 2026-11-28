"""Untrained obstacle candidates from one compensated AV2 sweep in ego coordinates."""

import numpy as np
from scipy import ndimage


def detect(cloud):
    roi = (
        np.isfinite(cloud).all(1)
        & (cloud[:, 0] > 0)
        & (cloud[:, 0] < 50)
        & (np.abs(cloud[:, 1]) < 14)
    )
    points = cloud[roi]
    if not len(points):
        return []
    horizontal = points[:, :2] + [0, 14]
    tiles = np.floor(horizontal / 4).astype(int)
    # Fit a 10th percentile in each 4 m tile. The neighborhood median limits
    # raised ground estimates on tiles covered mostly by an obstacle.
    cells = tiles[:, 0] * 7 + tiles[:, 1]
    order = np.lexsort((points[:, 2], cells))
    ids, first, counts = np.unique(cells[order], return_index=True, return_counts=True)
    ground = np.full((13, 7), np.nan)
    ground.flat[ids] = points[order[first + ((counts - 1) * 0.1).astype(int)], 2]

    def local_height(values):
        values = values[np.isfinite(values)]
        return np.median(values) if len(values) else np.nan

    smooth = ndimage.generic_filter(ground, local_height, size=3, mode="nearest")
    above = points[:, 2] - smooth[tiles[:, 0], tiles[:, 1]]
    raised = (above >= 0.25) & (above <= 3)
    points = points[raised]
    fine = np.floor(horizontal[raised] / 0.35).astype(int)
    grid = np.zeros((143, 80), bool)
    grid[fine[:, 0], fine[:, 1]] = True
    groups, n = ndimage.label(grid, structure=np.ones((3, 3), bool))
    group = groups[fine[:, 0], fine[:, 1]]
    group_order = np.argsort(group, kind="stable")
    members, first, counts = np.unique(
        group[group_order], return_index=True, return_counts=True
    )
    result = []
    for label, start, count in zip(members, first, counts):
        if count < 12:
            continue
        xyz = points[group_order[start : start + count]]
        mean = xyz[:, :2].mean(axis=0)
        centered = xyz[:, :2] - mean
        _, vecs = np.linalg.eigh(centered.T @ centered)
        along = vecs[:, -1]
        across = np.array([-along[1], along[0]])
        axes = np.column_stack((along, across))
        aligned = np.column_stack((centered @ axes, xyz[:, 2]))
        low, high = np.quantile(aligned, [0.02, 0.98], axis=0)
        size = high - low + [0.30, 0.30, 0.20]
        if not (
            0.8 <= size[0] <= 14 and 0.5 <= size[1] <= 4.5 and 0.35 <= size[2] <= 4
        ):
            continue
        mid = (low + high) / 2
        xy = mean + axes @ mid[:2]
        yaw = np.arctan2(along[1], along[0])
        result.append(
            dict(
                id=f"cluster_{label:05d}",
                dims=size.tolist(),
                se3=[
                    float(np.cos(yaw / 2)),
                    0.0,
                    0.0,
                    float(np.sin(yaw / 2)),
                    *xy.tolist(),
                    float(mid[2]),
                ],
            )
        )
    return result
