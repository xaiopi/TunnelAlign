# SPDX-License-Identifier: GPL-3.0-only
"""从局部表面残差与图像细节估计位姿修正量，并复核对齐质量。"""
import cv2, numpy as np
from align_structure import smooth, scaleK, grad, mapxy, get, jac, warp_k


def texture(pc, photo, K):
    H, W = photo.shape[:2]
    s = min(1.75, 2100 / max(H, W), 1.38 * np.sqrt(len(pc) / (H * W)))
    g = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(
        g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    ).astype("f")
    k = scaleK(K, s)
    h, w = g.shape
    a = smooth(g, 2.2) - g
    y = a / (1 + np.abs(a) / 40)
    # 局部投影坐标下估计表面高频残差，去除深度斜率。
    P = pc[: min(len(pc), 2500000)]  # 已在输入侧均匀乱序
    c = np.min([1.0, np.sqrt(len(P) / (h * w)) * 0.94])
    p = scaleK(k, c)
    uv = mapxy(P, np.eye(4), p)
    margin = int(0.14 * p[0, 0] + 8)
    xy = uv + margin
    H1, W1 = round(h * c) + 2 * margin, round(w * c) + 2 * margin
    valid = (xy[:, 0] > 1) & (xy[:, 0] < W1 - 2) & (xy[:, 1] > 1) & (xy[:, 1] < H1 - 2)
    if not valid.all():
        xy = xy[valid]
        P = P[valid]
    ip = np.rint(xy).astype("i")
    idx = ip[:, 1] * W1 + ip[:, 0]

    def bin(v=None):
        return np.bincount(idx, weights=v, minlength=H1 * W1).reshape(H1, W1).astype("f")

    n = bin()
    denom = np.maximum(smooth(n, 1.45), 0.00001)
    zmap = smooth(bin(P[:, 2]), 1.45) / denom
    dx, dy = grad(zmap)
    xx, yy = np.meshgrid(np.arange(W1, dtype="f"), np.arange(H1, dtype="f"))
    zz = (
        zmap
        + dx * (xx - smooth(bin(xy[:, 0]), 1.45) / denom)
        + dy * (yy - smooth(bin(xy[:, 1]), 1.45) / denom)
    )
    res = 1000 * (P[:, 2] - get(zz, xy))
    valid = (get(denom, xy) > 0.46) & (np.abs(res) < 1.8)
    z = res[valid].clip(-1, 1)
    return zmap, y, P[valid], z, s


def render(P, val, T, k, shape):
    H, W = shape
    A = (k @ T[:3, :]).astype("f")
    u, v, z = (P @ A[:, :3].T + A[:, 3]).T
    u = u / z
    v = v / z
    i = u.astype("i")
    j = v.astype("i")
    mask = (i >= 0) & (i < W - 1) & (j >= 0) & (j < H - 1) & (z > 0.01)
    idx = (j * W + i)[mask]
    dx = (u - i)[mask].astype("f")
    dy = (v - j)[mask].astype("f")
    a = val[mask]
    b = a * dy
    c = a - b
    count = H * W
    r = np.bincount(idx, weights=c * (1 - dx), minlength=count)
    r += np.bincount(idx + 1, weights=c * dx, minlength=count)
    r += np.bincount(idx + W, weights=b * (1 - dx), minlength=count)
    r += np.bincount(idx + W + 1, weights=b * dx, minlength=count)
    return r.reshape(H, W).astype("f")


def tiles(P, z, image, T, k, d, span=32, tile=256):
    h, w = image.shape
    cloud = render(P, z, T, k, image.shape)
    cloud -= smooth(cloud, 2.0)
    photo = image
    C = []
    U = []
    V = []
    Sig = []
    scores = []
    # 滑动局部表面片，用归一化的响应峰估计偏移，并对同一刚体运动作几何一致性检验。
    for y0 in range(0, h - tile + 1, max(32, int(tile * 0.43))):
        for x0 in range(0, w - tile + 1, max(32, tile // 2)):
            a, b = x0 + span, y0 + span
            x, y = x0 + tile - span, y0 + tile - span
            c = cloud[b:y, a:x]
            if c.std() < 0.035:
                continue
            corr = cv2.matchTemplate(photo[y0 : y0 + tile, x0 : x0 + tile], c, cv2.TM_CCORR)
            _, f, _, (i, j) = cv2.minMaxLoc(corr)
            quality = (f - corr.mean()) / max(corr.std(), 0.001)
            if quality < (3.35 if span > 20 else 2.83 if span > 7 else 2.1):
                continue

            def peak(r):
                a, b, c = r
                return 0.5 * (a - c) / min(a + c - 2 * b, -1e-7)

            dx = peak(corr[j, i - 1 : i + 2]) if 0 < i < 2 * span else 0
            dy = peak(corr[j - 1 : j + 2, i]) if 0 < j < 2 * span else 0
            C.append([x0 + tile / 2, y0 + tile / 2])
            V.append([i + dx - span, j + dy - span])
            Sig.append(quality)
    if len(C) < 5:
        return np.empty((0, 3)), np.empty((0, 2)), np.array([])
    C = np.array(C)
    V = np.array(V)
    S = np.array(Sig)
    xyz = P[::12] @ T[:3, :3].T + T[:3, 3]
    uv = xyz[:, :2] / xyz[:, 2:] * k.diagonal()[:2] + k[:2, 2]
    # 用表面片本身的三维深度
    yx = (uv / (tile * 0.25)).astype("i")
    zgrid = np.zeros((int(h / (tile * 0.25)) + 2, int(w / (tile * 0.25)) + 2), "f")
    valid = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    zgrid[yx[valid, 1], yx[valid, 0]] = xyz[valid, 2]
    zgrid = cv2.medianBlur(zgrid, 3)
    ab = (C / (tile * 0.25)).astype("i")
    dep = zgrid[ab[:, 1], ab[:, 0]].astype("d")
    dep[dep <= 0] = d
    X = np.column_stack([(C - k[:2, 2]) / k.diagonal()[:2], np.ones(len(C))]) * dep[:, None]
    return X, V, S


def fit(X, V, S, k, tol=2.5):
    if len(S) < 5:
        return None, 0
    J = np.stack(jac(X, k), axis=1)
    g = np.einsum("bji,bjk->bik", J, J)
    v = np.einsum("bji,bj->bi", J, V)
    prior = np.diag([1 / 0.03**2] * 3 + [1 / 0.08**2] * 3)
    choice = np.random.default_rng(530)
    sig = np.maximum(S - 3.15, 0.15).clip(0.05, 5)
    ids = choice.choice(len(S), size=(1300, 4), p=sig / sig.sum())
    ap = np.linalg.solve(g[ids].sum(1) + prior * (tol * 0.60) ** 2, v[ids].sum(1)[..., None])[
        ..., 0
    ]
    ap = np.vstack([ap, np.zeros(6)])
    diff = (ap @ J.reshape(-1, 6).T - V.ravel()).reshape(len(ap), -1, 2)
    r = np.sum(diff * diff, axis=2)
    wg = np.minimum(sig + 0.3, 2.5)
    win = np.argmax((1 / (1 + r / tol**2) ** 2) @ wg - (np.sum((ap @ prior) * ap, axis=1) * 0.22))
    a = ap[win]
    for t in [tol * 1.5, tol, tol * 0.7, tol * 0.62]:
        err = np.linalg.norm(J @ a - V, axis=1)
        weights = wg / (1 + (err / t) ** 2) ** 2
        a = np.linalg.solve(
            (weights @ g.reshape(len(S), -1)).reshape(6, 6) + prior * (t * 0.67) ** 2, weights @ v
        )
    n = int((np.linalg.norm(J @ a - V, axis=1) < tol).sum())
    if n < 5:
        return None, n
    return warp_k(k, a[:3], a[3:]), n


def refine(P, z, y, s, K, T, d):
    k = scaleK(K, s)
    L = min(y.shape)
    logs = []
    scales = [
        (min(55, L // 12), min(L // 2, 340), 3.15),
        (min(16, L // 23), min(L // 2, 260), 1.55),
        (6, min(L // 2, 226), 1.1),
    ]
    if L < 910:
        scales = [
            (24, min(L // 2, 245), 3.1),
            (12, min(L // 2, 213), 2.1),
            (7, min(L // 2, 206), 1.75),
        ]
    for j, (span, tile, tol) in enumerate(scales):
        X, V, S = tiles(P, z, y, T, k, d, span, tile)
        R, n = fit(X, V, S, k, tol)
        if R is not None:
            T = R @ T
        logs.append((len(S), n, T.copy()))
        if j == 0 and n < 5 and L > 780 and len(S) > 25:
            break
    return T, logs


def verify(P, z, y, s, K, T):
    # 重新计算未重叠的局部窗口，检查残差峰在两像素以内的块数。
    k = scaleK(K, s)
    h, w = y.shape
    a = render(P, z, T, k, (h, w))
    a -= smooth(a, 2.0)
    rows = max(3, round(h / 204))
    cols = max(3, round(w / 204))
    count = 0
    valid = 0
    peaks = []
    span = 8
    grid = []
    for b in range(rows):
        for c in range(cols):
            x0 = c * w // cols
            x1 = (c + 1) * w // cols
            y0 = b * h // rows
            y1 = (b + 1) * h // rows
            patch = a[y0 + span : y1 - span, x0 + span : x1 - span]
            if patch.size < 1024 or patch.std() < 0.035:
                continue
            valid += 1
            corr = cv2.matchTemplate(y[y0:y1, x0:x1], patch, cv2.TM_CCORR)
            _, top, _, (i, j) = cv2.minMaxLoc(corr)
            v = float((top - corr.mean()) / max(corr.std(), 0.0001))
            if (i - span) ** 2 + (j - span) ** 2 <= 4 and v > (1.83 if max(h, w) < 1300 else 2.18):
                count += 1
                grid.append((c, b))
                peaks.append(v)
    spread = len(set(i[0] for i in grid)) * len(set(i[1] for i in grid)) / max(1, rows * cols)
    return dict(
        count=count,
        valid=valid,
        score=round(count / max(1, valid), 4),
        spread=round(spread, 4),
        strength=round(float(np.median(peaks)), 2) if peaks else 0,
    )
