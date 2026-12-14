# SPDX-License-Identifier: GPL-3.0-only
"""Build the Windows x64 release from the verified example assets."""
from importlib import metadata
from pathlib import Path
import os
import json
import struct
import sys
import shutil
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parent
VERSION = "2.1.1"


def notices(out):
    for package in (
        "numpy",
        "Pillow",
        "opencv-python-headless",
        "PyQt5",
        "PyQt5-Qt5",
        "PyQt5-sip",
        "pyinstaller",
    ):
        dist = metadata.distribution(package)
        for f in dist.files or ():
            if not f.name.lower().startswith(("license", "copying", "copyright")):
                continue
            src = Path(dist.locate_file(f))
            if not src.is_file():
                continue
            dst = out / package / str(f)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
    for f in ["LICENSE_PYTHON.txt", "LICENSE.txt"]:
        src = Path(sys.base_prefix) / f
        if src.exists():
            shutil.copyfile(src, out / "Python.txt")
            break


def resources():
    assets = ROOT / "assets"
    site = assets / "浏览"
    meta = json.loads((assets / "样例" / "相机内参.json").read_text("utf8"))
    if [r["id"] for r in meta] != ["3_2_074"]:
        raise ValueError("内置样例不匹配")
    names = [
        "index.json",
        "样例/相机内参.json",
        "样例/点云/3_2_074.ply",
        "样例/照片/" + meta[0]["image"],
    ]
    manifest = json.loads((assets / "index.json").read_text("utf8"))
    expected = {"黑白点云查看器.html", "结构配准报告.html", "逐组结果.csv"}
    for item in (
        "3_1_004",
        "3_2_074",
        "3_2_075",
        "3_2_080",
        "3_2_089",
        "3_2_090",
        "3_2_091",
        "3_2_092",
        "3_3_037",
        "3_3_044",
    ):
        expected.add("预览数据/" + item + ".js")
        expected.add("照片/" + item + ".jpg")
    if {n.lower() for n in manifest} != expected or len(manifest) != 23:
        raise ValueError("资源清单不匹配")
    for file, size in manifest.items():
        if (site / file).stat().st_size != size:
            raise ValueError(file)
        names.append("浏览/" + file)
    for name in names:
        f = assets / name
        if not f.is_file():
            raise FileNotFoundError(f)
        yield f, f.relative_to(ROOT).parent


def main():
    if sys.platform != "win32" or struct.calcsize("P") != 8:
        raise SystemExit("请用 Windows x64 Python 构建。")
    if not (ROOT / "assets" / "index.json").exists():
        raise SystemExit("请先运行 python prepare_examples.py")
    os.chdir(ROOT)
    target = "TunnelAlign-" + VERSION + "-win-x64"
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "licenses"
        report.mkdir()
        notices(report)
        conf = Path(tmp) / "version.txt"
        conf.write_text(
            """VSVersionInfo(ffi=FixedFileInfo(filevers=(2,1,1,0),prodvers=(2,1,1,0),mask=0x3f,flags=0,OS=0x40004,fileType=1,subtype=0,date=(0,0)),
kids=[StringFileInfo([StringTable('080404B0',[StringStruct('FileDescription','TunnelAlign · 隧道衬砌点云与图像配准'),StringStruct('ProductName','TunnelAlign'),StringStruct('ProductVersion','2.1.1'),StringStruct('FileVersion','2.1.1')])]),VarFileInfo([VarStruct('Translation',[2052,1200])])])""",
            encoding="utf8",
        )
        cmd = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-m",
            "PyInstaller",
            "--onefile",
            "--noupx",
            "--noconfirm",
            "--windowed",
            "--name",
            target,
            "--icon",
            "tunnel.ico",
            "--version-file",
            str(conf),
        ]
        for f in ["compare.html", "tunnel.ico", "LICENSE", "THIRD_PARTY.md"]:
            cmd += ["--add-data", f + ":."]
        cmd += ["--add-data", str(report) + ":licenses"]
        for f, dest in resources():
            cmd += ["--add-data", str(f) + ":" + str(dest)]
        # Some Python distributions ship extension dependencies in Library/bin.
        lib = Path(sys.base_prefix) / "Library" / "bin"
        for stem in [
            "libexpat",
            "libssl-3-x64",
            "libcrypto-3-x64",
            "libmpdec-4",
            "libbz2",
            "liblzma",
            "ffi",
            "zlib",
        ]:
            f = lib / (stem + ".dll")
            if f.is_file():
                cmd += ["--add-binary", str(f) + ":."]
        for name in [
            "tkinter",
            "matplotlib",
            "IPython",
            "scipy",
            "pandas",
            "PyQt5.QtWebEngineWidgets",
            "PyQt5.QtWebEngineCore",
            "PyQt5.QtWebChannel",
            "PyQt5.QtQml",
            "PyQt5.QtQuick",
        ]:
            cmd += ["--exclude-module", name]
        subprocess.run([*cmd, "register_xyzi.py"], check=True)
    print(ROOT / "dist" / (target + ".exe"))


if __name__ == "__main__":
    main()
