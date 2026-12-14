# SPDX-License-Identifier: GPL-3.0-only
"""估计输入点云到相机的刚性变换，依据结构方向、局部起伏与跨区域一致性筛选。"""
import numpy as np
from align_structure import prepare, pipeline, centred
from fine import texture, refine, verify


def resolve(pc, I, photo, K):
    if len(pc) < 2000 or min(photo.shape[:2]) < 160:
        return None, dict(reason="insufficient_input")
    if not np.isfinite(pc).all() or np.mean(pc[:, 2] > 0.05) < 0.7:
        return None, dict(reason="bad_initial_view")
    if max(K[0, 0], K[1, 1]) > max(photo.shape[:2]) * 6:
        return None, dict(reason="extreme_focal_length")
    # 不根据输入顺序建立任何对应。对于外部有序 PLY 先打散，避免只取部分扫描行。
    if len(pc) > 2500000 and np.median(np.linalg.norm(pc[1:2049] - pc[:2048], axis=1)) < 0.02:
        idx = np.random.default_rng(913).permutation(len(pc))
        pc = pc[idx]
        I = I[idx]
    A, Z, B, k, pad = prepare(pc, I, photo, K)
    T, st = pipeline(A, Z, B, k, pad)
    if T is None:
        return None, dict(reason="insufficient_structure")
    coarse = T.copy()
    _, y, P, z, s = texture(pc, photo, K)
    if len(P) < 3000:
        return None, dict(reason="insufficient_detail")
    d = float(np.median(P[::103, 2]))
    candidates = []

    def attempt(T, method):
        M, logs = refine(P, z, y, s, K, T, d)
        votes = verify(P, z, y, s, K, M)
        v = votes["score"]
        spread = votes["spread"]
        last = logs[-1][1] if len(logs) == 3 else 0
        rank = v * (0.5 + 0.5 * spread) + 0.04 * min(1.0, last / 40)
        if np.linalg.norm(M[:3, 3]) > 0.45 or np.trace(M[:3, :3]) < 2.89:
            rank = -1.0
        candidates.append(
            (
                rank,
                M,
                dict(
                    verification=votes, start=method, levels=[[int(m), int(q)] for m, q, _ in logs]
                ),
            )
        )
        return rank

    ok = attempt(T, "edge")
    if ok < 0.29:
        for j, V in enumerate(centred(pc, A, Z, B, k, pad)):
            if attempt(V, "edge_center_" + str(j + 1)) >= 0.32:
                break
    # 原始观测可能已接近重合，以同样的局部三维一致性检验决定是否采用此解。
    if max(t[0] for t in candidates) < 0.21:
        attempt(np.eye(4), "near")
    best, T, details = max(candidates, key=lambda a: a[0])
    v = details["verification"]
    valid = bool(
        best >= 0.145 and v["count"] >= 4 and v["spread"] >= 0.24 and len(details["levels"]) == 3
    )
    info = dict(
        coarse=coarse.tolist(),
        score=float(st["score"]),
        structure_pts=st["count"],
        detail_pts=len(P),
        hypotheses=len(candidates),
        quality=round(best, 5),
        verified=valid,
        **details
    )
    if not valid:
        info.update(reason="weak_support")
        return None, info
    return T, info


def match_structure(pc, intensity, photo, K):
    M, info = resolve(pc, intensity, photo, K)
    v = info.get("verification", {})
    info["matches"] = v.get("valid", 0)
    info["inliers"] = v.get("count", 0)
    info["units"] = "verification_windows"
    return M, info
