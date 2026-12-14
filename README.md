# TunnelAlign

**隧道衬砌黑白点云与照片的自动配准工具**。支持三维选点、结构叠加、刚性位姿估计、分组批处理和回投误差分析。主程序可离线运行。

[Windows x64 便携版](https://github.com/xaiopi/TunnelAlign/releases/download/v2.1.1/TunnelAlign-2.1.1-win-x64.exe) · [10 组配准示例](https://github.com/xaiopi/TunnelAlign/releases/download/v2.1.1/TunnelAlign-samples.zip) · [版本与校验文件](https://github.com/xaiopi/TunnelAlign/releases/tag/v2.1.1)

![示例 3_2_074 的结构叠加对照，左侧为错位输入，右侧为配准结果](preview.png)

## 快速开始

1. 下载并双击 `TunnelAlign-2.1.1-win-x64.exe`。Windows 10/11 x64 无需另装 Python。程序内置一组完整样例和 10 组离线交互预览。
2. 选择 `3_2_074` 并点击「开始配准」。双击结果行可查看本次计算的对照页。点击「查看 10 组配准报告」可打开打包时生成的固定报告。
3. 需要重算全部示例时，把 `TunnelAlign-samples.zip` 与 EXE 放在同一目录后启动，也可在窗口中点击「选择数据包」。保留 ZIP，无需手动解压。确认已配对 10 组，勾选「全部配对」并开始计算。
4. 在「黑白三维」中拖动旋转，滚轮缩放，按住 Shift 拖动平移。在「结构叠加」中调整浓度查看轮廓。青色仅用来显示结构响应。

每次计算写入独立的结果目录，包含 CSV、逐组 JSON 和可单独打开的 HTML 对照页。点击「打开本次结果」即可定位。首次打开内置报告时会在当前用户的本地缓存中保存静态预览。

## 使用自己的数据

选择「自选文件夹」，指定点云、照片、内参和结果位置，点击「检查配对」。选择**直接配准**可对输入估计相机位姿。普通输入没有参考位姿，界面不显示真值误差。输入点云需大致处于相机视场内，两种观测应有足够的结构和细节重叠。

| 输入 | 约定 |
| --- | --- |
| 点云 | 小端二进制 PLY。每点依次为 float32 x、y、z 和 uint8 intensity。单位为米，X 向右、Y 向下、Z 向前 |
| 图像 | 主文件名与 PLY 相同。建议先校正镜头畸变 |
| 内参 | JSON 数组。图像尺寸和 K 均采用 EXIF 转正后的图像坐标，K 不含斜切量 |

以下条目对应 `example.ply` 和 `example.jpg`。请替换为自己的内参。

```json
[
  {
    "id": "example",
    "image": "example.jpg",
    "width": 1600,
    "height": 1200,
    "K": [[1200, 0, 799.5], [0, 1200, 599.5], [0, 0, 1]]
  }
]
```

程序输出的 `camera_from_input` 是从输入点云坐标到相机坐标的 4×4 刚性变换矩阵，使用列向量，平移单位为米。证据不足时该字段为 `null`。请同时查看覆盖范围、局部验证窗口及叠加图。

## 方法与测试

求解器接收 XYZ、单通道强度、原图和已知内参 K。先对深度不连续、暗线及边缘方向做多尺度匹配，利用拼接缝、螺栓手孔和剥落轮廓建立粗位姿。再用局部表面起伏与图像细节修正六自由度变换，并通过分区一致性验证筛选候选。计算不依赖语义标签或逐点像素对应。另提供 RootSIFT + PnP 对照算法。

「复现错位测试」仅适用于初始已对齐的输入。每组按固定种子加入 3° 旋转和 80 mm 平移。已知变换 Q 仅用于构造测试输入和事后评价。对每个原始点 p 比较 TQp 与 p 的图像投影，以整组全部点的误差第 95 百分位作为 P95。

本次 10 组样例均返回了位姿，9 组 P95 不超过 3 像素。各组 P95 的中位数为 0.275 像素，`3_2_089` 为 3.957 像素。结果仅用于核对这些样例的错位恢复，不代表独立测量精度。预览会抽稀，数值按完整点云计算。不同平台和数值库可能带来差异。

## 从源码运行

推荐使用 Python 3.13 x64 与虚拟环境。以下命令在仓库根目录的 PowerShell 中执行。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m unittest -v
& $py register_xyzi.py
```

自选文件夹配准不需要示例包。要从命令行运行随附的 10 组样例，将 ZIP 放在仓库根目录后执行以下命令。

```powershell
& $py register_xyzi.py --run --archive .\TunnelAlign-samples.zip --ids 3_2_074 --perturb --dst .\output
& $py register_xyzi.py --run --archive .\TunnelAlign-samples.zip --all --perturb --dst .\output
```

省略 `--perturb` 即为直接配准。使用 `--algorithm sift` 可切换为对照算法。自有数据可通过 `--clouds`、`--photos` 和 `--params` 指定。

## 构建 Windows 便携版

构建时需要与此版本匹配的示例 ZIP。建议使用短英文路径的虚拟环境。准备脚本校验 ZIP 的 SHA-256，重新计算 10 组报告并写入 `assets/`。若需重新生成，请先移走已有的 `assets/`。

```powershell
& $py -m pip install -r requirements-build.txt
& $py prepare_examples.py .\TunnelAlign-samples.zip
& $py build_windows.py
```

构建产物位于 `dist/`。完整样例包可独立保留在主程序旁。验证下载文件时可用 `Get-FileHash -Algorithm SHA256 .\TunnelAlign-samples.zip` 与 Release 的 `SHA256SUMS.txt` 比较。

## 贡献与许可

请先阅读 [贡献指南](CONTRIBUTING.md)。项目代码采用 [GNU GPL v3.0](LICENSE)。第三方组件保留各自的许可条款，详见 [第三方软件说明](THIRD_PARTY.md)。代码许可证不自动授予示例照片和点云的再分发权利。
