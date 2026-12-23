"""Measure enclosed background components in axial BraTS predictions."""
import numpy as np


def axial_hole_areas(mask):
    """Each enclosed voxel gets its 4-connected in-plane component's area."""
    from scipy import ndimage

    areas = np.zeros(mask.shape, dtype=np.int32)
    for plane, out in zip(mask, areas):
        ys = np.flatnonzero(plane.any(axis=1))
        xs = np.flatnonzero(plane.any(axis=0))
        if len(ys) < 2 or len(xs) < 2:
            continue
        box = np.s_[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
        labels, count = ndimage.label(~plane[box])
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        sizes[0] = 0
        for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
            sizes[edge] = 0
        out[box] = sizes[labels]
    return areas


def holes_to_fill(areas, max_area):
    """-1 fills all enclosed components, 0 disables filling."""
    if type(max_area) is not int or max_area < -1:
        raise ValueError("max_hole_area must be -1 or a nonnegative integer")
    if max_area == -1:
        return areas > 0
    return (areas > 0) & (areas <= max_area)
