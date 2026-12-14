# SPDX-License-Identifier: GPL-3.0-only
"""隧道衬砌点云与图像自动配准。"""
import os, sys, csv, json, zlib, time, argparse, re
from datetime import datetime
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import cv2
from PIL import Image, ImageOps
from evaluation import disturbance, calc, DT
from portable import (
    HOME,
    DATA,
    SAMPLE_PATHS,
    ARCHIVE,
    default_input,
    results_dir,
    is_archive,
    read_index,
    unpack,
    report_folder,
)
from align_intensity import match

from solver import match_structure
from comparison import save_case

METHODS = {"structure": "结构边缘与局部起伏", "sift": "RootSIFT + PnP RANSAC"}
cv2.setNumThreads(1)
DEFAULT = [*default_input(), results_dir()]
TITLES = ["点云目录", "照片目录", "相机内参", "结果目录"]


def clean(x):
    return Path(str(x).strip().strip('"')).expanduser().resolve()


def pairs(paths):
    if any(not str(x).strip() for x in paths):
        raise ValueError("请填全四个位置。")
    pc, imgs, meta, results = map(clean, paths)
    archive = is_archive([pc, imgs, meta])
    if not archive:
        for i, f in enumerate([pc, imgs]):
            if not f.is_dir():
                raise ValueError(TITLES[i] + "不存在。请点击“浏览”重新选择。")
        if not meta.is_file():
            raise ValueError("请选择相机内参 JSON 文件。")
    if results.exists() and not results.is_dir():
        raise ValueError("结果目录不能是文件。")
    if results in [pc, imgs]:
        raise ValueError("请选择独立的结果目录，避免混入输入数据。")
    if archive:
        cfg, members = read_index(meta)
    else:
        cfg = json.loads(meta.read_text("utf-8-sig"))
    if not isinstance(cfg, list):
        raise ValueError("相机内参应为 JSON 列表。")
    accepted = {}
    skip = 0
    seen = set()
    for j, row in enumerate(cfg, 1):
        if not isinstance(row, dict) or any(
            k not in row for k in ["id", "K", "image", "width", "height"]
        ):
            raise ValueError(f"第 {j} 条内参缺少 id、K、image、width 或 height。")
        name = str(row["id"])
        img = str(row["image"])
        if (
            not name
            or name in [".", ".."]
            or re.search(r'[\\/:*?"<>|\x00-\x1f]', name + img)
            or name.endswith((".", " "))
            or (
                hasattr(os.path, "isreserved")
                and (os.path.isreserved(name) or os.path.isreserved(img))
            )
            or Path(img).name != img
            or Path(img).stem.casefold() != name.casefold()
        ):
            raise ValueError(f"第 {j} 条图像名与编号不匹配。")
        if (
            name[0] in "=+-@"
            or any(ord(c) < 32 for c in name)
            or name.strip() != name
            or name.casefold() in ("本次设置", "运行汇总", "配准结果", "对照")
        ):
            raise ValueError(f"第 {j} 条编号无效。")
        ply = pc / (name + ".ply")
        photo = imgs / img
        if archive:
            if ("点云/" + ply.name) not in members or ("照片/" + photo.name) not in members:
                skip += 1
                continue
            ply = pc
            photo = None
        elif not ply.is_file() or not photo.is_file():
            skip += 1
            continue
        if name.casefold() in seen:
            raise ValueError("内参中存在重复编号 " + name)
        seen.add(name.casefold())
        K = np.asarray(row["K"], dtype="d")
        if (
            K.shape != (3, 3)
            or abs(K[0, 1]) + abs(K[1, 0]) > 1e-8
            or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1])
        ):
            raise ValueError(name + " 的相机矩阵 K 无效。")
        accepted[name] = (ply, photo, row)
    if not accepted:
        raise ValueError("未找到 PLY、同名照片和内参同时存在的编号，请检查三个输入位置。")
    return accepted, skip


def cloud(path):
    props = []
    n = 0
    with path.open("rb") as f:
        if (
            f.readline(80).strip() != b"ply"
            or f.readline(80).strip() != b"format binary_little_endian 1.0"
        ):
            raise ValueError("需要小端二进制 PLY。")
        while True:
            line = f.readline(4096)
            if not line or f.tell() > 65536:
                raise ValueError("PLY 头格式错误。")
            a = line.split()
            if a[:2] == [b"element", b"vertex"]:
                n = int(a[2])
            elif a[:1] == [b"property"]:
                props.append(tuple(a[1:]))
            elif a == [b"end_header"]:
                break
        offset = f.tell()
    if (
        props != [(b"float", b"x"), (b"float", b"y"), (b"float", b"z"), (b"uchar", b"intensity")]
        or not n
        or path.stat().st_size != offset + n * DT.itemsize
    ):
        raise ValueError("请选点云_XYZI。每点需依次为 float x、y、z 和 uchar intensity。")
    return np.memmap(path, mode="r", offset=offset, dtype=DT, shape=(n,))


def solve(item, sim, algorithm="structure", folder=None):
    path, image, r = item
    p = cloud(path)
    with Image.open(image) as im:
        photo = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    if photo.shape[:2] != (r["height"], r["width"]):
        raise ValueError("照片转正后尺寸与内参文件不符。")
    K = np.array(r["K"], dtype="d")
    seed = zlib.crc32(("tunnel-1214-" + str(r["id"])).encode("utf8")) & 0x7FFFFFFF
    pc = np.column_stack([p[k] for k in "xyz"])
    if not np.isfinite(pc).all():
        raise ValueError("点云含无效坐标。")
    if sim:
        Q = disturbance(seed)
        for a in range(0, len(p), 350000):
            b = slice(a, a + 350000)
            pc[b] = pc[b] @ Q[:3, :3].T + Q[:3, 3]
    else:
        Q = np.eye(4)
    if algorithm == "structure":
        M, stats = match_structure(pc, p["intensity"].copy(), photo, K)
    else:
        M, stats = match(pc, p["intensity"].copy(), photo, K, seed)
    shape = photo.shape[:2]
    del pc, photo
    result = dict(
        algorithm=algorithm,
        points=len(p),
        **stats,
        estimated=False,
        seed=seed,
        perturbed=sim,
        status="匹配不足 8 对" if stats["matches"] < 8 else "未通过几何检验",
        camera_from_input=None,
    )
    if algorithm == "structure":
        result["status"] = {
            "insufficient_input": "输入过少",
            "bad_initial_view": "初始视角不符",
            "extreme_focal_length": "焦距超出范围",
            "insufficient_structure": "结构边缘不足",
            "insufficient_detail": "有效表面不足",
            "weak_support": "结构一致性不足",
        }.get(stats.get("reason"), "未通过几何检验")
    if sim:
        result["injected"] = Q.tolist()
    if M is not None and np.isfinite(M).all():
        result.update(estimated=True, status="已估计位姿", camera_from_input=M.tolist())
        if sim:
            A = M @ Q
            result["p95_px"] = calc(p, K, A)
            result["rotation_deg"] = float(
                np.rad2deg(np.arccos(np.clip((A[:3, :3].trace() - 1) / 2, -1, 1)))
            )
            result["translation_mm"] = float(
                1000 * np.linalg.norm(M[:3, 3] - np.linalg.inv(Q)[:3, 3])
            )
    if folder is not None:
        try:
            save_case(folder, path.stem, image, p, K, shape, Q, M, stats.get("coarse"), result)
        except Exception as exc:
            result["display_error"] = str(exc) or type(exc).__name__
    return result


def run(paths, selected, sim, emit, stop, algorithm="structure"):
    accepted, skip = pairs(paths)
    names = selected or list(accepted)
    if not all(i in accepted for i in names):
        raise ValueError("未配对的编号：" + "、".join(i for i in names if i not in accepted))
    if len(set(names)) != len(names):
        raise ValueError("请勿重复选择同一个编号。")
    folder = clean(paths[-1]) / (
        datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ("_加扰动" if sim else "_原始输入")
    )
    folder.mkdir(parents=True, exist_ok=False)

    def save(file, x):
        file.write_text(
            json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
        )

    save(
        folder / "本次设置.json",
        {"ids": names, "perturbed": sim, "skipped": skip, "method": METHODS[algorithm]},
    )
    emit("start", (str(folder), len(names)))
    n = good = errors = 0
    good3 = 0
    with (folder / "配准结果.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "编号",
                "点数",
                "验证窗口数" if algorithm == "structure" else "匹配对数",
                "通过窗口数" if algorithm == "structure" else "内点数",
                "状态",
                "是否估计位姿",
                "扰动测试P95_px",
                "耗时_s",
                "算法",
                "扰动旋转误差_deg",
                "扰动平移误差_mm",
            ]
        )
        for name in names:
            if stop():
                break
            emit("active", (name, n, len(names)))
            t = time.monotonic()
            try:
                with unpack(accepted[name]) as item:
                    result = solve(item, sim, algorithm, folder)
            except Exception as e:
                result = dict(
                    estimated=False, status="输入或计算错误", error=str(e) or type(e).__name__
                )
                errors += 1
            result["id"] = name
            result["seconds"] = round(time.monotonic() - t, 2)
            n += 1
            good += int(result["estimated"])
            good3 += int(result.get("p95_px") is not None and result.get("p95_px") <= 3)
            save(folder / (name + ".json"), result)
            writer.writerow(
                [
                    name,
                    result.get("points"),
                    result.get("matches"),
                    result.get("inliers"),
                    result["status"],
                    int(result["estimated"]),
                    result.get("p95_px"),
                    result["seconds"],
                    METHODS[algorithm],
                    result.get("rotation_deg"),
                    result.get("translation_mm"),
                ]
            )
            f.flush()
            emit("record", result)
    info = dict(
        processed=n,
        estimated=good,
        p95_within_3=good3 if sim else None,
        errors=errors,
        stopped=n < len(names),
        directory=str(folder),
    )
    save(folder / "运行汇总.json", info)
    emit("done", info)
    return info


def gui(basepaths, selftest=None, algorithm="structure", perturb=False):
    import PyQt5
    from PyQt5 import QtCore as C, QtWidgets as W, QtGui as G

    plugins = Path(PyQt5.__file__).resolve().parent / "Qt5" / "plugins"
    if plugins.is_dir():
        C.QCoreApplication.setLibraryPaths([str(plugins)])
        os.environ["QT_PLUGIN_PATH"] = str(plugins)
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugins / "platforms")
    C.QCoreApplication.setAttribute(C.Qt.AA_EnableHighDpiScaling, True)
    C.QCoreApplication.setAttribute(C.Qt.AA_UseHighDpiPixmaps, True)
    app = W.QApplication([sys.argv[0]])
    app.setWindowIcon(G.QIcon(str(Path(__file__).resolve().parent / "tunnel.ico")))
    if app.platformName() == "offscreen":
        for font in ("msyh.ttc", "msyhbd.ttc"):
            G.QFontDatabase.addApplicationFont(
                str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / font)
            )
    app.setFont(G.QFont("Microsoft YaHei UI", 10))
    app.setStyle("Fusion")
    app.setStyleSheet(
        """
    QWidget {color:#1b3545;background:#f4f7f9;font-size:14px}
    QFrame#card{background:white;border:1px solid #d8e2e8;border-radius:10px}
    QFrame#card QLabel{background:transparent}
    QLabel#heading{font-weight:600;font-size:22px;color:#102f42}
    QLabel#note{font-size:13px;color:#546e80}
    QLabel#message{color:#146253;font-weight:600}
    QLineEdit,QComboBox {background:white;border:1px solid #c7d4dc;border-radius:5px;padding:6px;min-height:20px;selection-background-color:#14665e}
    QLineEdit:focus,QComboBox:focus{border:1px solid #087a71}
    QPushButton{background:#fff;border:1px solid #bdced7;border-radius:5px;padding:7px 15px;min-height:19px}
    QPushButton:hover{background:#e4f2ef;border:1px solid #5c958e}
    QPushButton#go{background:#086b62;color:white;border-color:#086b62;font-weight:600;min-width:104px}
    QPushButton#go:hover{background:#04534d}
    QPushButton:disabled,QPushButton#go:disabled,QLineEdit:disabled,QComboBox:disabled{color:#91a5ae;background:#edf1f4;border-color:#d7e1e6}
    QProgressBar{background:#e1e7ea;border:none;border-radius:3px;height:6px}
    QProgressBar::chunk{background:#0b8172;border-radius:3px}
    QTableWidget{background:white;alternate-background-color:#f5f8fa;border:1px solid #d8e2e8;selection-background-color:#d0eee9;selection-color:#123a39;outline:0}
    QHeaderView::section{color:#425b6d;background:#e4edf1;padding:6px;border:none}
    """
    )

    class Job(C.QThread):
        message = C.pyqtSignal(str, object)

        def __init__(self, paths, ids, sim, alg):
            super().__init__()
            self.args = paths, ids, sim
            self.alg = alg

        def run(self):
            try:
                run(*self.args, self.message.emit, self.isInterruptionRequested, self.alg)
            except Exception as e:
                self.message.emit("fail", str(e) or type(e).__name__)

    class Window(W.QWidget):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("隧道衬砌 · 自动配准 2.1.1")
            screen = app.primaryScreen().availableGeometry()
            self.setMinimumSize(824, 550)
            self.resize(min(1020, screen.width() - 36), min(714, screen.height() - 50))
            self.worker = None
            self.folder = None
            self.verified = False
            v = W.QVBoxLayout(self)
            v.setContentsMargins(21, 15, 21, 15)
            v.setSpacing(8)

            def label(txt, kind=""):
                obj = W.QLabel(txt)
                obj.setObjectName(kind)
                obj.setTextFormat(C.Qt.PlainText)
                return obj

            def button(txt, fn):
                b = W.QPushButton(txt)
                b.clicked.connect(fn)
                b.setCursor(C.Qt.PointingHandCursor)
                return b

            header = W.QHBoxLayout()
            logo = label("")
            logo.setPixmap(app.windowIcon().pixmap(36, 36))
            header.addWidget(logo)
            header.addWidget(label("隧道衬砌 · 点云与图像配准", "heading"))
            header.addStretch()
            header.addWidget(label("黑白 XYZI   /   无语义标签", "note"))
            v.addLayout(header)
            card = W.QFrame()
            card.setObjectName("card")
            grid = W.QGridLayout(card)
            grid.setContentsMargins(16, 14, 16, 14)
            grid.setVerticalSpacing(8)
            grid.setHorizontalSpacing(12)
            self.edits = []
            self.inputs = []
            self.localWidgets = []
            self.packPath = Path(basepaths[0]) if is_archive(basepaths) else ARCHIVE
            self.source = W.QComboBox()
            self.source.addItems(["内置样例", "ZIP 数据包", "自选文件夹"])
            initial = (
                1
                if is_archive(basepaths)
                else (0 if list(map(clean, basepaths[:3])) == list(map(clean, SAMPLE_PATHS)) else 2)
            )
            self.source.setCurrentIndex(initial)
            self.packLabel = label("", "note")
            self.locate = button("选择数据包…", self.pickPack)
            line = W.QHBoxLayout()
            line.addWidget(self.source)
            line.addSpacing(8)
            line.addWidget(self.packLabel, 1)
            grid.addWidget(label("配准数据"), 0, 0)
            grid.addLayout(line, 0, 1)
            grid.addWidget(self.locate, 0, 2)
            self.inputs.extend([self.source, self.locate])
            for i, caption in enumerate(TITLES):
                cap = label(caption)
                grid.addWidget(cap, i + 1, 0)
                value = str(basepaths[i]) if initial == 2 or i == 3 else ""
                e = W.QLineEdit(value)
                e.setCursorPosition(0)
                e.setToolTip(e.text())
                e.textChanged.connect(self.modified)
                self.edits.append(e)
                grid.addWidget(e, i + 1, 1)
                b = button("浏览…", lambda _, j=i: self.browse(j))
                grid.addWidget(b, i + 1, 2)
                self.inputs.extend([b, e])
                if i < 3:
                    self.localWidgets.extend([cap, e, b])
            grid.setColumnStretch(1, 1)
            v.addWidget(card)
            row = W.QHBoxLayout()
            self.check = button("检查配对", self.refresh)
            self.tip = label("", "message")
            row.addWidget(self.check)
            row.addWidget(self.tip, 1)
            self.view = button("黑白点云查看器", self.viewer)
            self.view.setToolTip("打开内置的 10 组三维预览，不运行配准")
            row.addWidget(self.view)
            v.addLayout(row)
            methods = W.QHBoxLayout()
            methods.addWidget(label("配准算法"))
            self.algorithm = W.QComboBox()
            self.algorithm.addItems(["结构边缘 + 局部起伏", "RootSIFT + PnP（旧版）"])
            self.algorithm.setCurrentIndex(int(algorithm == "sift"))
            self.inputs.append(self.algorithm)
            methods.addWidget(self.algorithm)
            methods.addStretch()
            self.bench = button("查看 10 组配准报告", self.report)
            methods.addWidget(self.bench)
            v.addLayout(methods)
            opt = W.QHBoxLayout()
            self.which = W.QComboBox()
            self.which.setMinimumWidth(130)
            self.all = W.QCheckBox("全部配对")
            self.all.toggled.connect(self.change)
            self.mode = W.QComboBox()
            self.mode.addItems(["直接配准（不加扰动）", "复现错位测试（3° / 80 mm）"])
            self.mode.setCurrentIndex(int(perturb))
            self.mode.currentIndexChanged.connect(self.change)
            self.algorithm.currentIndexChanged.connect(self.change)
            self.go = button("开始配准", self.start)
            self.go.setObjectName("go")
            self.inputs.extend([self.check, self.all, self.which, self.mode])
            for w in [label("编号"), self.which, self.all]:
                opt.addWidget(w)
            opt.addStretch()
            opt.addWidget(self.mode)
            opt.addWidget(self.go)
            v.addLayout(opt)
            self.hint = label("", "note")
            self.hint.setWordWrap(True)
            v.addWidget(self.hint)
            self.progress = W.QProgressBar()
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.progress.setTextVisible(False)
            self.progress.setFixedHeight(6)
            v.addWidget(self.progress)
            self.table = W.QTableWidget(0, 6)
            self.table.setMinimumHeight(74)
            self.table.setHorizontalHeaderLabels(
                ["编号", "三维点数", "验证窗口", "通过窗口", "状态", "P95 (px)"]
            )
            self.table.cellDoubleClicked.connect(lambda *_: self.show_case())
            self.table.verticalHeader().hide()
            hh = self.table.horizontalHeader()
            hh.setSectionResizeMode(W.QHeaderView.Stretch)
            hh.setSectionResizeMode(4, W.QHeaderView.ResizeToContents)
            self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
            self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
            self.table.setShowGrid(False)
            self.table.setAlternatingRowColors(True)
            v.addWidget(self.table, 1)
            last = W.QHBoxLayout()
            self.info = label("选择编号后点击“开始配准”。每次运行新建一个结果文件夹。", "note")
            self.info.setWordWrap(True)
            last.addWidget(self.info, 1)
            self.cancel = button("结束本批", self.stop)
            self.cancel.setEnabled(False)
            self.open = button("打开本次结果", self.openresult)
            self.open.setEnabled(False)
            self.compare = button("查看配准对照", self.show_case)
            self.compare.setEnabled(False)
            last.addWidget(self.cancel)
            last.addWidget(self.compare)
            last.addWidget(self.open)
            v.addLayout(last)
            self.source.currentIndexChanged.connect(self.switch)
            self.switch(initial, True)

        def paths(self):
            mode = self.source.currentIndex()
            if mode == 2:
                return [e.text() for e in self.edits]
            raw = SAMPLE_PATHS if mode == 0 else [self.packPath] * 3
            return [*map(str, raw), self.edits[-1].text()]

        def switch(self, index, opening=False):
            for w in self.localWidgets:
                w.setVisible(index == 2)
            self.packLabel.setText(
                [
                    "3_2_074　·　可直接运行，另有 10 组交互预览",
                    self.packPath.name + "　·　按需读取，无需解压",
                    "请选择点云目录、照片目录和相机内参",
                ][index]
            )
            if not opening:
                self.mode.setCurrentIndex(int(index != 2))
            self.refresh()

        def pickPack(self):
            s = W.QFileDialog.getOpenFileName(
                self, "选择配准数据包", str(self.packPath.parent), "ZIP 数据包 (*.zip)"
            )[0]
            if s:
                self.packPath = Path(s)
                if self.source.currentIndex() == 1:
                    self.switch(1)
                else:
                    self.source.setCurrentIndex(1)

        def modified(self):
            self.verified = False
            self.go.setEnabled(False)
            self.tip.setText("路径已更改，请检查配对。")

        def browse(self, j):
            f = clean(self.edits[j].text()) if self.edits[j].text() else Path.home()
            d = str(f if f.is_dir() else f.parent)
            s = (
                W.QFileDialog.getOpenFileName(self, "选择相机内参", d, "JSON (*.json)")[0]
                if j == 2
                else W.QFileDialog.getExistingDirectory(self, "选择" + TITLES[j], d)
            )
            if s:
                self.edits[j].setText(str(Path(s)))
                self.edits[j].setCursorPosition(0)
                self.refresh()

        def refresh(self):
            current = self.which.currentText()
            self.verified = False
            self.which.clear()
            self.tip.setToolTip("")
            try:
                records, skip = pairs(self.paths())
                self.which.addItems(list(records))
                for name in [current, "3_2_074"]:
                    if name in records:
                        self.which.setCurrentText(name)
                        break
                self.tip.setText(
                    f"已配对 {len(records)} 组"
                    + (f"，另有 {skip} 组缺少点云或照片" if skip else "，编号与内参对应")
                )
                self.verified = True
            except Exception as e:
                self.tip.setText(str(e)[:42])
                self.tip.setToolTip(str(e))
            for e in self.edits:
                e.setToolTip(e.text())
            self.view.setEnabled((DATA / "index.json").exists())
            self.bench.setEnabled((DATA / "index.json").exists())
            self.change()

        def change(self, *_):
            self.which.setEnabled(self.verified and not self.all.isChecked())
            self.go.setEnabled(self.verified)
            self.go.setText(
                "配准全部 " + str(self.which.count()) + " 组"
                if self.all.isChecked()
                else "开始配准"
            )
            if self.algorithm.currentIndex() == 0:
                self.hint.setText(
                    "以结构边缘粗配准，再用局部起伏复核。表中记录独立验证窗口数。"
                    + (
                        "适用于原本已对齐的输入，自动加扰动并计算回投误差。"
                        if self.mode.currentIndex()
                        else "直接输入不加扰动，不计算真值误差。"
                    )
                )
            elif self.mode.currentIndex():
                self.hint.setText(
                    "先人为错位再估计恢复变换。仅对初始已经对齐的点云和照片使用此测试。"
                )
            else:
                self.hint.setText(
                    "直接读取所选 XYZI 点云和原图。匹配不足 8 对或未通过几何检验时，不会生成位姿。"
                )

        def display(self, name, ident=""):
            try:
                W.QApplication.setOverrideCursor(C.Qt.WaitCursor)
                dest = report_folder() / name
                url = C.QUrl.fromLocalFile(str(dest))
                if ident:
                    url.setFragment(ident)
                if not G.QDesktopServices.openUrl(url):
                    raise OSError("请用浏览器打开 " + str(dest))
            except Exception as e:
                W.QMessageBox.warning(self, "打开预览失败", str(e))
            finally:
                W.QApplication.restoreOverrideCursor()

        def report(self):
            self.display(
                "结构配准报告.html",
                self.which.currentText() if self.source.currentIndex() != 2 else "",
            )

        def show_case(self):
            j = self.table.currentRow()
            if j < 0:
                j = self.table.rowCount() - 1
            if j < 0 or not self.folder:
                return
            file = Path(self.folder) / "对照" / (self.table.item(j, 0).text() + ".html")
            if file.exists():
                G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(str(file)))
            else:
                W.QMessageBox.information(
                    self, "提示", "该组无对照图，请查看输出 JSON 的错误原因。"
                )

        def viewer(self):
            self.display(
                "黑白点云查看器.html",
                self.which.currentText() if self.source.currentIndex() != 2 else "",
            )

        def openresult(self):
            if self.folder:
                G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(self.folder))

        def start(self):
            if not self.verified or self.worker:
                return
            self.folder = None
            self.open.setEnabled(False)
            self.table.setRowCount(0)
            self.compare.setEnabled(False)
            names = (
                ["验证窗口", "通过窗口"]
                if not self.algorithm.currentIndex()
                else ["匹配对", "内点"]
            )
            self.table.setHorizontalHeaderLabels(["编号", "三维点数", *names, "状态", "P95 (px)"])
            self.go.setEnabled(False)
            self.cancel.setEnabled(True)
            self.progress.setValue(0)
            self.info.setText("正在检查文件…")
            for w in self.inputs:
                w.setEnabled(False)
            self.worker = Job(
                self.paths(),
                [] if self.all.isChecked() else [self.which.currentText()],
                bool(self.mode.currentIndex()),
                "sift" if self.algorithm.currentIndex() else "structure",
            )
            self.worker.message.connect(self.eventmsg)
            self.worker.finished.connect(self.finish)
            self.worker.start()

        def stop(self):
            if self.worker:
                self.worker.requestInterruption()
                self.cancel.setEnabled(False)
                self.info.setText("本组完成后停止，保留已写入的结果。")

        def eventmsg(self, k, d):
            if k == "start":
                self.folder, total = d
                self.open.setEnabled(True)
                self.open.setToolTip(self.folder)
                self.progress.setRange(0, total)
            elif k == "active":
                self.info.setText(f"正在配准 {d[0]}　 ·　 第 {d[1]+1} / {d[2]} 组")
            elif k == "record":
                j = self.table.rowCount()
                self.table.insertRow(j)
                for a, txt in enumerate(
                    [
                        d["id"],
                        format(d["points"], ",") if "points" in d else "—",
                        d.get("matches", "—"),
                        d.get("inliers", "—"),
                        d["status"],
                        ("%.3f" % d["p95_px"]) if d.get("p95_px") is not None else "—",
                    ]
                ):
                    y = W.QTableWidgetItem(str(txt))
                    y.setTextAlignment(C.Qt.AlignCenter)
                    y.setToolTip(d.get("error", str(txt)))
                    if a == 4:
                        y.setForeground(G.QColor("#086452" if d["estimated"] else "#914217"))
                    if a == 5 and d.get("p95_px") is not None and d["p95_px"] > 3:
                        y.setForeground(G.QColor("#A33D16"))
                    self.table.setItem(j, a, y)
                self.table.scrollToBottom()
                self.progress.setValue(j + 1)
                self.compare.setEnabled(True)
            elif k == "done":
                note = (
                    "已停止" if d["stopped"] else "运行完成"
                ) + f"　处理 {d['processed']} 组，估计出位姿 {d['estimated']} 组"
                if d.get("p95_within_3") is not None:
                    note += f"，P95 ≤ 3 px 共 {d['p95_within_3']} 组"
                if d["errors"]:
                    note += f"，出错 {d['errors']} 组。悬停查看原因。"
                self.info.setText(note)
            elif k == "fail":
                self.info.setText("无法运行　" + d[:100])
                self.info.setToolTip(d)
            if selftest and k in ("fail", "done"):
                self.testresult = (k, d)

        def finish(self):
            self.worker.deleteLater()
            self.worker = None
            self.cancel.setEnabled(False)
            for w in self.inputs:
                w.setEnabled(True)
            self.change()
            if selftest:
                C.QTimer.singleShot(150, self.snapshot)

        def snapshot(self):
            print(self.tip.text(), self.info.text(), self.testresult, flush=True)
            if (DATA / "index.json").exists():
                report_folder()
            self.grab().save(str(selftest))
            app.exit(0 if self.testresult[0] == "done" and not self.testresult[1]["errors"] else 3)

        def closeEvent(self, event):
            if self.worker:
                self.stop()
                event.ignore()
            else:
                event.accept()

    win = Window()
    win.show()
    if selftest:
        if not win.verified:
            raise ValueError(win.tip.text())
        C.QTimer.singleShot(180, win.go.click)
        C.QTimer.singleShot(180000, lambda: app.exit(4))
    return app.exec_()


def main():
    ap = argparse.ArgumentParser(
        description="黑白点云与照片配准，默认打开窗口，添加 --run 启用命令行。"
    )
    for key, dest in zip(["clouds", "photos", "params", "dst"], DEFAULT):
        ap.add_argument("--" + key, default=str(dest))
    ap.add_argument("--algorithm", choices=["structure", "sift"], default="structure")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--ids", nargs="+")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--ui-test", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--direct", action="store_true")
    a = ap.parse_args()
    paths = [a.clouds, a.photos, a.params, a.dst]
    if a.direct and a.perturb:
        ap.error("不能同时选择直接配准和错位测试")
    if a.demo and a.archive:
        ap.error("不能同时选择内置样例和外部数据包")
    if a.archive:
        paths = [str(a.archive)] * 3 + [a.dst]
    if a.demo:
        paths = [*map(str, SAMPLE_PATHS), a.dst]
    if a.run:
        if bool(a.ids) == a.all:
            ap.error("请选择 --ids 编号 或 --all 其中之一")

        def out(k, d):
            if k in ("start", "record", "done"):
                print(k, json.dumps(d, ensure_ascii=False), flush=True)

        report = run(paths, a.ids, a.perturb, out, lambda: False, a.algorithm)
        return 2 if report["errors"] else 0
    example = is_archive(paths) or list(map(clean, paths[:3])) == list(map(clean, SAMPLE_PATHS))
    return gui(paths, a.ui_test, a.algorithm, (a.perturb or example) and not a.direct)


if __name__ == "__main__":
    sys.exit(main())
