# SPDX-License-Identifier: GPL-3.0-only
from pathlib import Path
import json, base64
import numpy as np
from PIL import Image, ImageOps
from io import BytesIO

HERE = Path(__file__).resolve().parent


def pack(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")


def build(path, info):
    template = (HERE / "compare.html").read_text("utf-8-sig")
    template = template.replace("/*payload*/", pack(info))
    path.write_text(template, encoding="utf8")


def save_case(folder, name, image, p, K, shape, Q, M, coarse, result):
    dst = folder / "对照"
    dst.mkdir(exist_ok=True)
    # 预览均匀抽取，无语义筛选。不在页面中保存逐点 UV 或标签。
    ind = np.arange(0, len(p), max(1, int(np.ceil(len(p) / 265000))))
    sub = p[ind]
    blob = base64.b64encode(sub.tobytes()).decode("ascii")
    with Image.open(image) as im:
        pic = ImageOps.exif_transpose(im).convert("RGB")
        pic.thumbnail((1500, 1500))
        b = BytesIO()
        pic.save(b, format="JPEG", quality=91)
    uri = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")
    item = dict(
        id=name,
        image=uri,
        blob=blob,
        K=K.tolist(),
        height=shape[0],
        width=shape[1],
        injected=Q.tolist(),
        coarse=coarse,
        T=M.tolist() if M is not None else None,
    )
    if result.get("p95_px") is not None:
        item["final"] = {
            "p95": result["p95_px"],
            "rotation_deg": result["rotation_deg"],
            "translation_mm": result["translation_mm"],
        }
    if result.get("verification"):
        item["verification"] = result["verification"]
    build(dst / (name + ".html"), dict(cases=[item], has_reference=result["perturbed"]))
