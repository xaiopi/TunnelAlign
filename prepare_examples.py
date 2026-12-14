# SPDX-License-Identifier: GPL-3.0-only
"""从对应版本的示例 ZIP 重新计算报告并生成可离线浏览的资源。"""
import argparse
import base64
import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from register_xyzi import pairs, cloud, solve
from portable import unpack
from comparison import build, pack
from evaluation import calc
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
SAMPLE_SHA256 = "21709025408efeec12e55d47584664befc4398268a5a602321e5136d3a8743e2"
DEMO = "3_2_074"


def preview(item, site):
    path, image, r = item
    pc = cloud(path)
    size = min(len(pc), 260000 if r["id"] == DEMO else 120000)
    sub = pc[np.linspace(0, len(pc) - 1, size, dtype=int)]
    xyz = np.column_stack([sub[k] for k in "xyz"]).astype("d")
    low = xyz.min(0)
    step = np.maximum(np.ptp(xyz, axis=0) / 65535, 1e-12)
    encoded = np.empty(size, np.dtype([("xyz", "<u2", (3,)), ("I", "u1")]))
    encoded["xyz"] = np.rint((xyz - low) / step)
    encoded["I"] = sub["intensity"]
    depth = float(np.median(xyz[:, 2]))
    spacing = depth * np.sqrt(r["width"] * r["height"] / size) / max(r["K"][0][0], r["K"][1][1])
    data = dict(
        id=r["id"],
        n=len(pc),
        d=depth,
        step=spacing / 0.0003,
        low=low.tolist(),
        scale=step.tolist(),
        packed=base64.b64encode(encoded.tobytes()).decode("ascii"),
    )
    (site / "预览数据" / (r["id"] + ".js")).write_text(
        "packedCloud(" + pack(data) + ");", encoding="utf8"
    )
    with Image.open(image) as im:
        pic = ImageOps.exif_transpose(im).convert("RGB")
        pic.thumbnail((1400, 1400))
        pic.save(site / "照片" / r["image"], format="JPEG", quality=86)


def evaluate(item):
    path, _, row = item
    result = solve(item, True)
    pc = cloud(path)
    K = np.asarray(row["K"], dtype="d")
    Q = np.asarray(result["injected"])
    result["initial"] = {"p95": calc(pc, K, Q)}
    if "coarse" in result:
        result["structure"] = {"p95": calc(pc, K, np.asarray(result["coarse"]) @ Q)}
    result.setdefault("verification", dict(valid=0, count=0))
    if result["estimated"]:
        result["T"] = result["camera_from_input"]
        result["final"] = dict(
            p95=result["p95_px"],
            rotation_deg=result["rotation_deg"],
            translation_mm=result["translation_mm"],
        )
    return {**row, **result}


def report(site, rows, catalog):
    valid = [r["final"]["p95"] for r in rows if r.get("final", {}).get("p95") is not None]
    summary = {
        "n": len(rows),
        "accepted": len(valid),
        "pass": sum(e <= 3 for e in valid),
        "coarse_pass": sum(
            (r.get("structure", {}).get("p95") if r.get("structure") else float("inf")) <= 3
            for r in rows
        ),
        "median": float(np.median(valid)) if valid else None,
    }
    build(site / "结构配准报告.html", {"summary": summary, "cases": rows})
    view = (ROOT / "viewer.html").read_text("utf-8-sig").replace("/*catalog*/", pack(catalog))
    (site / "黑白点云查看器.html").write_text(view, encoding="utf8")
    with (site / "逐组结果.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "编号",
                "原图宽",
                "原图高",
                "点数",
                "初始P95_px",
                "粗配准P95_px",
                "最终P95_px",
                "旋转误差_deg",
                "平移误差_mm",
                "是否估计",
                "状态",
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["id"],
                    r["width"],
                    r["height"],
                    r["points"],
                    r["initial"]["p95"],
                    r.get("structure", {}).get("p95"),
                    r.get("p95_px"),
                    r.get("rotation_deg"),
                    r.get("translation_mm"),
                    int(r["estimated"]),
                    r["status"],
                ]
            )
    print(summary)


def prepare(archive):
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SAMPLE_SHA256:
            raise ValueError(
                "示例包校验失败。请使用 v2.1.1 的 TunnelAlign-samples.zip。自有数据请在主窗口载入。"
            )
    data = ROOT / "assets"
    if data.exists():
        raise FileExistsError("assets 已存在。重新生成前请先将该目录移至其他位置。")
    items, skipped = pairs([archive] * 3 + [ROOT / "build"])
    if len(items) != 10 or skipped or DEMO not in items:
        raise ValueError("示例不完整")
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        target = Path(work) / "assets"
        sample = target / "样例"
        site = target / "浏览"
        for d in [site / "预览数据", site / "照片", sample / "点云", sample / "照片"]:
            d.mkdir(parents=True)
        rows = []
        for i, (name, value) in enumerate(items.items(), 1):
            with unpack(value) as item:
                path, image, cfg = item
                if name == DEMO:
                    shutil.copyfile(path, sample / "点云" / path.name)
                    shutil.copyfile(image, sample / "照片" / image.name)
                    (sample / "相机内参.json").write_text(pack([cfg]), encoding="utf8")
                preview(item, site)
                outcome = evaluate(item)
                rows.append(outcome)
                print(i, name, outcome.get("p95_px"), outcome["status"], flush=True)
        report(site, rows, [r[2] for r in items.values()])
        manifest = {
            f.relative_to(site).as_posix(): f.stat().st_size
            for f in sorted(site.rglob("*"))
            if f.is_file()
        }
        (target / "index.json").write_text(pack(manifest), encoding="utf8")
        target.rename(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=ROOT / "TunnelAlign-samples.zip")
    prepare(parser.parse_args().archive.resolve())
