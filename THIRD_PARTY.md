# Third-party software

TunnelAlign's code is distributed under GPL-3.0-only. Its components retain their respective copyright notices and licenses. The Windows build collects applicable notices under `licenses/` in its application bundle.

| Component | License or notice | Upstream code |
| --- | --- | --- |
| CPython | Python Software Foundation License | [CPython](https://github.com/python/cpython) |
| PyQt5 5.15.11 | GNU GPL v3 | [PyQt5 source distribution](https://pypi.org/project/PyQt5/5.15.11/#files) |
| Qt 5.15.2 | See Qt licensing and the individual modules | [Qt sources](https://download.qt.io/archive/qt/5.15/5.15.2/single/) |
| PyQt5-sip | BSD license | [SIP](https://pypi.org/project/PyQt5-sip/) |
| NumPy 2.1.3 | BSD and bundled library notices | [NumPy](https://github.com/numpy/numpy/tree/v2.1.3) |
| opencv-python-headless 4.12.0.88 | MIT packaging, Apache-2.0 OpenCV and bundled notices | [Packaging](https://github.com/opencv/opencv-python) · [OpenCV](https://github.com/opencv/opencv/tree/4.12.0) |
| Pillow 11.1.0 | MIT-CMU and bundled notices | [Pillow](https://github.com/python-pillow/Pillow/tree/11.1.0) |
| PyInstaller | GPL with bootloader exception | [PyInstaller](https://github.com/pyinstaller/pyinstaller) |

To run with a different compatible Qt build, install the bindings and libraries in a Python environment and run `register_xyzi.py` from source. To rebuild the Windows executable, see the instructions in README.md.
