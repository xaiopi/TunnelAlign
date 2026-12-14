# SPDX-License-Identifier: GPL-3.0-only
import math
import numpy as np
import cv2
from align_intensity import uv

DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "u1")])


def disturbance(seed):
    rng = np.random.default_rng(seed)

    def direction():
        x = rng.normal(size=3)
        return x / np.linalg.norm(x)

    Q = np.eye(4)
    Q[:3, :3] = cv2.Rodrigues(direction() * np.deg2rad(3.0))[0]
    Q[:3, 3] = direction() * 0.08
    return Q


def calc(p, K, A):
    errors = np.empty(len(p), "f")
    for a in range(0, len(p), 250000):
        b = p[a : a + 250000]
        xyz = np.stack([b[k] for k in "xyz"], 1).astype("d")
        new = xyz @ A[:3, :3].T + A[:3, 3]
        delta = uv(new, K) - uv(xyz, K)
        err = np.hypot(delta[:, 0], delta[:, 1])
        err[(new[:, 2] <= 0) | ~np.isfinite(err)] = np.inf
        errors[a : a + len(xyz)] = err
    # 超出照片边框的点仍计入误差，移到相机背面的点按无穷大计。
    i = math.ceil(0.95 * len(p)) - 1
    errors.partition(i)
    return float(errors[i]) if np.isfinite(errors[i]) else None
