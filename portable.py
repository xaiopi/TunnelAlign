# SPDX-License-Identifier: GPL-3.0-only
"""Windows 便携配准。运行程序、数据存放位置与结果目录彼此独立。"""
from pathlib import Path
from contextlib import contextmanager
import tempfile, zipfile, os, sys, shutil, json, hashlib

FROZEN = getattr(sys, "frozen", False)
HOME = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
DATA = Path(sys._MEIPASS) / "assets" if FROZEN else HOME / "assets"
SAMPLE = DATA / "样例"
ARCHIVE = HOME / "TunnelAlign-samples.zip"
SAMPLE_PATHS = [SAMPLE / "点云", SAMPLE / "照片", SAMPLE / "相机内参.json"]
USER = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "TunnelAlign"


def results_dir():
    try:
        from PyQt5.QtCore import QStandardPaths

        docs = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        if docs and Path(docs).is_dir():
            return Path(docs) / "隧道衬砌配准结果"
    except Exception:
        pass
    return Path.home() / "隧道衬砌配准结果"


def default_input():
    for loc in [HOME / "配准数据", HOME]:
        d = [loc / "点云", loc / "照片", loc / "相机内参.json"]
        if all(p.exists() for p in d):
            return d
    if ARCHIVE.is_file():
        return [ARCHIVE] * 3
    if (HOME / "配准数据.zip").is_file():
        return [HOME / "配准数据.zip"] * 3
    if SAMPLE_PATHS[2].is_file():
        return SAMPLE_PATHS
    return [HOME / "点云", HOME / "照片", HOME / "相机内参.json"]


def is_archive(paths):
    return paths[0] == paths[1] == paths[2] and Path(paths[0]).suffix.lower() == ".zip"


def read_index(path):
    if not path.is_file():
        raise ValueError("请将 TunnelAlign-samples.zip 放在程序旁，或点击“选择数据包”指定 ZIP。")
    try:
        with zipfile.ZipFile(path) as z:
            info = z.getinfo("相机内参.json")
            if info.file_size > 16 * 1024 * 1024:
                raise ValueError("内参文件超出合理大小。")
            return json.loads(z.read(info).decode("utf-8-sig")), set(z.namelist())
    except (KeyError, zipfile.BadZipFile):
        raise ValueError("请使用包含相机内参、点云及照片的配准数据包。") from None


@contextmanager
def unpack(item):
    zpath, image, row = item
    if image is not None:
        yield item
        return
    name = str(row["id"])
    with tempfile.TemporaryDirectory(prefix="TunnelAlign_") as tmp:
        cloud = Path(tmp) / (name + ".ply")
        photo = Path(tmp) / str(row["image"])
        with zipfile.ZipFile(zpath) as z:
            for key, dest, limit in [
                ("点云/" + cloud.name, cloud, 1024**3),
                ("照片/" + photo.name, photo, 180 * 1024**2),
            ]:
                info = z.getinfo(key)
                if info.file_size > limit:
                    raise ValueError("单组文件过大，请通过自选文件夹读取。")
                with z.open(info) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, 2**20)
        yield (cloud, photo, row)


def report_folder():
    # 浏览器可在主窗口关闭后继续切换样本。只将静态预览放入用户缓存。
    site = DATA / "浏览"
    if not (DATA / "index.json").exists():
        raise ValueError("请先运行 prepare_examples.py 准备示例预览。")
    manifest = (DATA / "index.json").read_bytes()
    if not FROZEN:
        return site
    cache = USER / ("Preview_" + hashlib.sha256(manifest).hexdigest()[:14])
    for rel, size in json.loads(manifest).items():
        dst = cache / rel
        if dst.is_file() and dst.stat().st_size == size:
            continue
        dst.parent.mkdir(exist_ok=True, parents=True)
        tmp = dst.with_suffix(".part" + str(os.getpid()))
        shutil.copyfile(site / rel, tmp)
        os.replace(tmp, dst)
    return cache
