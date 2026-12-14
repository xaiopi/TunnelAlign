# SPDX-License-Identifier: GPL-3.0-only
"""从深度、强度和图像梯度提取方向特征，生成粗配准候选。"""
import math
import numpy as np
import cv2

cv2.setNumThreads(1)


def smooth(a, s):
    return cv2.GaussianBlur(a, (0, 0), s) if s > 0.01 else a


def scaleK(K, s):
    k = K.copy().astype(float)
    k[:2] *= s
    k[:2, 2] += (s - 1) / 2
    return k


def grad(a):
    return (
        cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3, scale=0.125),
        cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3, scale=0.125),
    )


def project(pc, I, k, h, w, pad):
    # 预留视场，避免人为位移把结构裁切。通过 XYZ 做非规则点栅格化。
    H = h + 2 * pad
    W = w + 2 * pad
    n = np.zeros(H * W, "f")
    z = n.copy()
    gray = n.copy()
    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[0, 2] + pad + 0.5, k[1, 2] + pad + 0.5
    for a in range(0, len(pc), 1200000):
        P = pc[a : a + 1200000]
        x, y, d = P.T
        inv = 1 / np.maximum(d, 0.001)
        u = (x * inv * fx + cx).astype("i")
        v = (y * inv * fy + cy).astype("i")
        c = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (d > 0.05)
        j = v * W + u
        if not c.all():
            j = j[c]
            d = d[c]
            i = I[a : a + len(P)][c]
        else:
            i = I[a : a + len(P)]
        n += np.bincount(j, minlength=W * H)
        z += np.bincount(j, weights=d, minlength=W * H)
        gray += np.bincount(j, weights=i, minlength=W * H)
    n = n.reshape(H, W)
    z = z.reshape(H, W)
    gray = gray.reshape(H, W)
    div = np.maximum(n, 1)
    z /= div
    gray /= div
    valid = (n > 0).astype("f")
    mask = smooth(valid, 1.3) > 0.34
    area = cv2.erode(mask.astype("u1"), np.ones((15, 15), "u1"))
    inside = smooth(valid, 0.85)
    Z = smooth(z, 0.85) / np.maximum(inside, 1e-5)
    G = smooth(gray, 0.85) / np.maximum(inside, 1e-5)

    # 外沿与缺测边界不作为几何约束。
    def detail(z, s):
        return z - smooth(z * mask, s) / np.maximum(smooth(mask.astype("f"), s), 1e-4)

    dz = detail(Z, 6) * 1000
    dx, dy = grad(dz)
    mag = cv2.magnitude(dx, dy)
    weight = mag**2 / (mag**2 + 0.85**2)
    dark = np.clip(-detail(G, 6) / 57, 0, 1)
    ridge = np.clip(dz / 5, 0, 1)
    # 宽凹槽的边缘、狭长凹缝与粗糙凹坑。双角方向可容忍两侧梯度极性相反。
    curve = np.clip((np.abs(dz) - 1.1) / 7, 0, 1)
    # 长直沟槽与孔口轮廓由方向张量共同编码，曲率通道保留局部破碎边缘。
    m = area * (0.65 * weight + 0.24 * dark + 0.11 * curve)
    dg = dx * dx + dy * dy + 1e-5
    e = np.stack(
        [
            m,
            area * (0.55 * ridge + 0.45 * dark),
            m * (dx * dx - dy * dy) / dg,
            m * 2 * dx * dy / dg,
        ],
        axis=2,
    )
    return e, Z


def photo_edges(photo, h, w):
    g = cv2.cvtColor(cv2.resize(photo, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    g = cv2.createCLAHE(clipLimit=1.65, tileGridSize=(8, 8)).apply(g).astype("f")
    g = smooth(g, 0.85)
    dx, dy = grad(g)
    mg = cv2.magnitude(dx, dy)
    d = np.maximum(3.2, np.percentile(mg, 73) * 1.4)
    m = mg * mg / (mg * mg + d * d)
    dark = np.clip((smooth(g, 6) - g) / float(3 * d), 0, 1)
    dg = dx * dx + dy * dy + 0.001
    return np.stack([m, dark, m * (dx * dx - dy * dy) / dg, m * 2 * dx * dy / dg], axis=2).astype(
        "f"
    )


def band(e, b):
    # 局部去均值抑制光照、脏污及非结构纹理。
    a = smooth(e, b)
    a -= smooth(a, max(4.5, b * 3.5))
    a *= np.array([1, 0.86, 0.9, 0.9], "f")
    return a


def warp_k(K, rv, t):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array(rv, dtype="d"))[0]
    T[:3, 3] = t
    return T


def coarse(A, B, k, pad, d):
    h, w = B.shape[:2]
    dim = max(h, w)
    rate = 235 / dim
    b = cv2.resize(B, None, fx=rate, fy=rate, interpolation=cv2.INTER_AREA)
    a = cv2.resize(A, None, fx=rate, fy=rate, interpolation=cv2.INTER_AREA)
    b = band(b, 1.12)
    a = band(a, 1.12)
    hh, ww = b.shape[:2]
    cx, cy = (np.array([k[0, 2], k[1, 2]]) + pad + 0.5) * rate - 0.5
    vals = []
    for ang in [-4.0, -2.0, 0.0, 2.0, 4.0]:
        for sc in [0.965, 1.0, 1.035]:
            G = cv2.getRotationMatrix2D((float(cx), float(cy)), -ang, sc)
            x = cv2.warpAffine(a, G, (a.shape[1], a.shape[0]))
            r = math.radians(ang)
            co = math.cos(2 * r)
            si = math.sin(2 * r)
            xx = x[:, :, 2] * co - x[:, :, 3] * si
            x[:, :, 3] = x[:, :, 3] * co + x[:, :, 2] * si
            x[:, :, 2] = xx
            scores = cv2.matchTemplate(x, b, cv2.TM_CCORR) / sc
            for _ in range(3):
                _, f, _, (u, v) = cv2.minMaxLoc(scores)
                vals.append((f, r, sc, pad - u / rate, pad - v / rate))
                scores[max(0, v - 6) : v + 7, max(0, u - 6) : u + 7] = -1e8
    vals.sort(reverse=True)
    keep = []
    transforms = []
    for score, roll, sc, dx, dy in vals:
        if any(
            (dx - x) ** 2
            + (dy - y) ** 2
            + (dim * 0.30 * (roll - r)) ** 2
            + (dim * 0.25 * (sc - t)) ** 2
            < (0.023 * dim) ** 2
            for r, t, x, y in keep
        ):
            continue
        keep.append((roll, sc, dx, dy))
        a = dx / k[0, 0] / sc
        b = dy / k[1, 1] / sc
        ts = d * (1 / sc - 1)
        for q in [0.83, 0.18]:
            transforms.append(
                warp_k(k, [-b * q, a * q, roll], [d * a * (1 - q), d * b * (1 - q), ts])
            )
        if len(keep) >= 6:
            break
    return transforms, vals


def jac(P, k):
    x, y, z = P.T
    u = x / z
    v = y / z
    zero = np.zeros_like(u)
    return (
        np.stack([-u * v, 1 + u * u, -v, 1 / z, zero, -u / z], 1) * k[0, 0],
        np.stack([-1 - v * v, u * v, u, zero, 1 / z, -v / z], 1) * k[1, 1],
    )


def sample(A, Z, k, pad, limit=18000):
    y, x = np.where(A[:, :, 0] > 0.10)
    if len(x) > limit:
        s = np.random.default_rng(38).choice(len(x), limit, replace=False)
        y, x = y[s], x[s]
    z = Z[y, x].astype("d")
    P = np.stack([(x - pad - k[0, 2]) / k[0, 0] * z, (y - pad - k[1, 2]) / k[1, 1] * z, z], axis=1)
    return P, A[y, x]


def mapxy(P, T, k):
    p = P @ T[:3, :3].T + T[:3, 3]
    return (p[:, :2] / p[:, 2:] * k.diagonal()[:2] + k[:2, 2]).astype("f")


def get(B, xy):
    if len(xy) > 30000:
        return np.concatenate([get(B, xy[i : i + 30000]) for i in range(0, len(xy), 30000)])
    return cv2.remap(B, xy[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[
        :, 0
    ]


def align(P, F, k, T, B, dX, dY, b, steps=10):
    # 局部白化参数，避免近似平面中平移与转角的强耦合。
    P1 = P @ T[:3, :3].T + T[:3, 3]
    Jx, Jy = jac(P1, k)
    w = F[:, 0].astype("d")
    w /= w.sum()
    H = Jx.T @ (Jx * w[:, None]) + Jy.T @ (Jy * w[:, None])
    H += np.diag([0.002, 0.002, 0.00001, 0.002, 0.002, 0.0002]) * np.diag(H)
    inv = np.linalg.inv(H)
    a = math.atan2(T[1, 0], T[0, 0])
    c, s = math.cos(2 * a), math.sin(2 * a)
    F = F.copy()
    F[:, 2], F[:, 3] = F[:, 2] * c - F[:, 3] * s, F[:, 3] * c + F[:, 2] * s

    def score(T):
        uv = mapxy(P, T, k)
        f = np.sum(get(B, uv) * F)
        return f, uv

    f, uv = score(T)
    for it in range(steps):
        gx = np.sum(get(dX, uv) * F, axis=1)
        gy = np.sum(get(dY, uv) * F, axis=1)
        g = (Jx.T @ gx + Jy.T @ gy) / max(f, 1.0)
        delta = inv @ g * (2.5 * b * b + 1.6)
        rms = np.sqrt(delta @ H @ delta)
        delta /= max(
            1,
            rms / (1.15 * b),
            np.linalg.norm(delta[:3]) / 0.027,
            np.linalg.norm(delta[3:]) / 0.077,
        )
        if rms < 0.013:
            break
        for alpha in (1, 0.45, 0.16):
            nT = warp_k(k, delta[:3] * alpha, delta[3:] * alpha) @ T
            nf, nuv = score(nT)
            if nf > f:
                break
        if nf <= f:
            break
        f, uv, T = nf, nuv, nT
    return f / len(P), T


def pipeline(A, Z, B, k, pad, debug=False):
    P, F = sample(A, Z, k, pad, 20000)
    if len(P) < 80:
        return None, {}
    d = np.median(P[:, 2])
    Ts, vals = coarse(A, B, k, pad, d)
    Ts.append(np.eye(4))
    log = []
    for n, b, keep, it in [
        (3750, 5, 4, 9),
        (7000, 2.6, 2, 10),
        (17000, 1.45, 1, 11),
        (20000, 0.68, 1, 16),
    ]:
        field = band(B, b)
        dx, dy = grad(field)
        fits = [align(P[:n], F[:n], k, T, field, dx, dy, b, it) for T in Ts]
        fits.sort(key=lambda x: -x[0])
        Ts = []
        for f, T in fits:
            if np.linalg.norm(T[:3, 3]) > 0.33 or T[:3, :3].trace() < 2.948:
                continue
            if any(np.linalg.norm(T - H) < 0.003 for H in Ts):
                continue
            Ts.append(T)
            if len(Ts) >= keep:
                break
        if not Ts:
            Ts = [fits[0][1]]
        log.append((fits[0][0], Ts[0].copy()))
    return Ts[0], dict(log=log, raw=vals[:3], score=fits[0][0], count=len(P))


def prepare(pc, I, photo, K):
    H, W = photo.shape[:2]
    s = min(1, 850 / max(H, W), 0.84 * np.sqrt(len(pc) / (H * W)))
    h, w = round(H * s), round(W * s)
    k = scaleK(K, s)
    pad = int(np.ceil(0.114 * k[0, 0] + 6))
    A, Z = project(pc, I, k, h, w, pad)
    B = photo_edges(photo, h, w)
    return A, Z, B, k, pad


def centred(pc, A, Z, B, k, pad):
    # 低置信度下，用投影重心产生一组额外的近视场候选。只以内部结构和局部一致性选择。
    a = pc[:: max(1, len(pc) // 150000)]
    a = a[a[:, 2] > 0.05]
    x, y = np.mean(a[:, :2] / a[:, 2:3], axis=0, dtype="d")
    d = float(np.median(a[:, 2]))
    P, F = sample(A, Z, k, pad, 6000)
    field = band(B, 3.2)
    dx, dy = grad(field)
    cand = []
    for deg in range(-4, 5):
        r = deg * np.pi / 180
        for t in (-0.072, 0, 0.072):
            q = 0.78
            T = warp_k(k, [y * q, -x * q, r], [-d * x * (1 - q), -d * y * (1 - q), t])
            h = T[:3, :3] @ np.array([x * d, y * d, d]) + T[:3, 3]
            T[:2, 3] -= h[:2]
            # 对比多角度的深度边缘与照片结构响应。
            v, _ = align(P, F, k, T, field, dx, dy, 3.2, 0)
            cand.append((float(v), T))
    cand.sort(key=lambda x: -x[0])
    return [item[1] for item in cand[:3]]
