"""Recover a photo's original orientation from its Roboflow copies, without a model.

Roboflow made 3 export copies of every training image: the image as uploaded, plus copies
with a random 90-degree turn, a 50% mirror and a random +-45 degree tilt. Copies without tilt
padding are almost always copies as uploaded, and those share one orientation; an augmented
copy that happened to get almost no tilt has a random turn. So the largest set of untilted
copies that match each other under no transform is the original orientation."""

from __future__ import annotations

import numpy as np


def dihedral(t: np.ndarray) -> list[np.ndarray]:
    """The 8 turns and mirror images of a square thumbnail; index 0 is the identity."""
    out = []
    for flip in (False, True):
        a = t[:, ::-1] if flip else t
        out += [np.rot90(a, k) for k in range(4)]
    return out


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of two standardised thumbnails."""
    return float((a * b).mean())


def best_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of `a` with the best-matching turn or mirror of `b`."""
    return max(corr(a, t) for t in dihedral(b))


def orientation_classes(idx: list[int], thumbs: np.ndarray, min_corr: float) -> list[list[int]]:
    """Split copies into sets that look the same without any turn or mirror, largest first.
    A copy joins the first set whose seed it matches under the identity at least `min_corr`
    and better than under any other of the 8 transforms."""
    classes: list[list[int]] = []
    for i in idx:
        for cl in classes:
            scores = [corr(thumbs[cl[0]], t) for t in dihedral(thumbs[i])]
            if scores[0] >= min_corr and scores[0] == max(scores):
                cl.append(i)
                break
        else:
            classes.append([i])
    return sorted(classes, key=len, reverse=True)
