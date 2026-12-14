# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import cv2


def uv(x, K):
    return x[:, :2] / x[:, 2:3] * K.diagonal()[:2] + K[:2, 2]


def raster(cloud, intensity, K, shape):
    h, w = shape
    zbuf = np.full(h * w, np.inf, "f")
    index = np.full(h * w, -1, "i")
    # 用最近表面作为 Z 缓冲；不利用原始扫描线或点序。
    for a in range(0, len(cloud), 380000):
        xyz = cloud[a : a + 380000]
        pix = np.rint(uv(xyz, K)).astype(np.int32)
        ok = (
            (xyz[:, 2] > 0)
            & (pix[:, 0] >= 0)
            & (pix[:, 0] < w)
            & (pix[:, 1] >= 0)
            & (pix[:, 1] < h)
        )
        j = np.flatnonzero(ok)
        k = pix[j, 1] * w + pix[j, 0]
        np.minimum.at(zbuf, k, xyz[j, 2])
        win = xyz[j, 2] == zbuf[k]
        index[k[win]] = a + j[win]
    has = index >= 0
    gray = np.zeros(h * w, "u1")
    gray[has] = intensity[index[has]]
    return gray.reshape(h, w), index.reshape(h, w), zbuf.reshape(h, w)


def match(cloud, intensity, photo, K, seed):
    cv2.setRNGSeed(int(seed))
    H, W = photo.shape[:2]
    # 稀疏点云若以大画幅栅格化，会产生过多空洞。用实际点数限制成像分辨率。
    s = min(1, 1280 / max(H, W), 0.8 * np.sqrt(len(cloud) / (W * H)))
    h, w = int(round(s * H)), int(round(s * W))
    S = np.array([[w / W, 0, (w / W - 1) / 2], [0, h / H, (h / H - 1) / 2], [0, 0, 1.0]])
    K2 = S @ K
    target = cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA)
    target = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    projected, idx, zmap = raster(cloud, intensity, K2, (h, w))
    available = (idx >= 0).astype("u1")
    available = cv2.erode(available, np.ones((7, 7), "u1"))
    enhanced = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def features(img, mask=None):
        detector = cv2.SIFT_create(nfeatures=3000, contrastThreshold=0.014)
        a, b = detector.detectAndCompute(enhanced.apply(img), mask)
        if b is not None:
            b = np.sqrt(b / (b.sum(1, keepdims=True) + 1e-8))
        return a, b

    pa, da = features(projected, available)
    pb, db = features(target)
    info = {
        "features_cloud": len(pa),
        "features_photo": len(pb),
        "matches": 0,
        "inliers": 0,
        "max_side": max(h, w),
    }
    if min(len(pa), len(pb)) < 8:
        return None, info
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def pairs(a, b):
        return {
            m.queryIdx: m.trainIdx
            for m, n in bf.knnMatch(a, b, k=2)
            if m.distance < 0.78 * n.distance
        }

    fwd = pairs(da, db)
    back = pairs(db, da)
    matches = [(i, j) for i, j in fwd.items() if back.get(j) == i]
    info["matches"] = len(matches)
    if len(matches) < 8:
        return None, info
    src = np.array([pa[i].pt for i, j in matches])
    dst = np.array([pb[j].pt for i, j in matches])
    # 用投影深度将源关键点提升到局部三维坐标。若周围深度跨越断边，保留最近像素的深度。
    q = np.rint(src).astype("i")
    z = zmap[q[:, 1], q[:, 0]].astype(float)
    obj = np.column_stack(((src - K2[:2, 2]) / K2.diagonal()[:2], np.ones(len(q)))) * z[:, None]
    ok, rv, tv, ids = cv2.solvePnPRansac(
        obj,
        dst,
        K2,
        None,
        iterationsCount=1200,
        reprojectionError=2.8,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or ids is None:
        return None, info
    ids = ids.ravel()
    info["inliers"] = len(ids)
    if len(ids) < 6:
        return None, info
    for bound in [2.2, 1.45, 1.0]:
        rv, tv = cv2.solvePnPRefineLM(obj[ids], dst[ids], K2, None, rv, tv)
        err = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K2, None)[0][:, 0] - dst, axis=1)
        good = np.flatnonzero(err <= bound)
        if len(good) < 8:
            break
        ids = good
    rv, tv = cv2.solvePnPRefineLM(obj[ids], dst[ids], K2, None, rv, tv)
    info["refine_inliers"] = len(ids)
    M = np.eye(4)
    M[:3, :3] = cv2.Rodrigues(rv)[0]
    M[:3, 3] = tv.ravel()
    return M, info
