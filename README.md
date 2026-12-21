# WHU-TLS 点云配准实验

2026 年春季矩阵计算与优化课程的第三个小组项目。给定两个扫描站采集的点云，我们比较两种方法将源站点云对齐到目标站的精度和耗时。

| 方法 | 初始位姿 | 精配准 |
| --- | --- | --- |
| [ICP](icp_method.py) | 单位矩阵 | 点到面 ICP，最大对应距离 0.05 |
| [FPFH + RANSAC + ICP](lp_icp_method.py) | 提取局部几何特征，匹配特征并用 RANSAC 估计刚体变换 | 点到面 ICP，默认最大对应距离 0.02 |

课程代码沿用 `run_lp_icp` 和 `lpicp` 命名。该实现使用手工设计的 FPFH 特征，无需训练或下载模型。两条流程共用输入点云，精配准的距离阈值有差异，结果反映整套流程的表现。

## 快速开始

建议使用 Python 3.12。在项目根目录执行以下命令。Windows PowerShell 用户将第二行换成 `.\.venv\Scripts\Activate.ps1`。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试会在临时目录创建模拟扫描，完成后自动清理。仅需检查安装或程序逻辑时，直接运行测试即可。

## 用真实扫描运行

仓库不包含 WHU-TLS 数据。以山地场景的 1 号站到 2 号站为例，在 `data/WHU-TLS/3-Mountain/` 下准备以下文件。

| 相对路径 | 内容 |
| --- | --- |
| `1-RawPointCloud/1.las` | 源站点云，也可使用 `.laz` |
| `1-RawPointCloud/2.las` | 目标站点云，也可使用 `.laz` |
| `3-GroundTruth/1-2/transformation.txt` | 源站到目标站的 4 × 4 变换矩阵。只有反向目录时，程序会对矩阵求逆 |

先运行一次基准实验，确认数据路径、站号和输出图正确。

```bash
python main.py --scene data/WHU-TLS/3-Mountain --pair 1 2 --experiments A --trials 1
```

选择多项实验可写成 `--experiments B C D`。直接运行 `python main.py` 会依次执行 A 至 E，每个条件重复 5 次。使用其他站对时，先检查真值目录。更多选项见 `python main.py --help` 和 [main.py](main.py) 中的 `REAL_DATA_CONFIG`。

## 实验与输出

图片保存在运行命令的工作目录，重复运行会覆盖同名图片。实验 A 还会保存两张 XY 投影图（`icp_registration_result.png` 和 `lp-icp_registration_result.png`），比较初始位置、预测位置和真值位置。

| 实验 | 改变的条件 | 输出 |
| --- | --- | --- |
| A · 基准精度 | 使用原始站间变换 | `result_A_baseline.png` |
| B · 旋转扰动 | 对源站额外旋转 0° 至 90°，同步更新真值 | `result_B_rotation.png` |
| C · 点云裁剪 | 分别保留两站中靠近联合质心的 30% 至 100% 的点 | `result_C_overlap.png` |
| D · 测量噪声 | 在归一化坐标中对两站分别加入高斯噪声 | `result_D_noise.png` |
| E · 运行时间 | 每站采样上限从 2,000 到 30,000 点 | `result_E_speed.png` |

实验 C 的横轴表示点保留比例。两站实际覆盖的公共区域取决于场景几何。实验 E 的横轴表示体素滤波前的采样上限，终端会输出滤波后实际参与配准的点数。计时覆盖各自的配准流程，不计入共用的数据读取和预处理时间。

## 如何读结果

- **RE** 为旋转误差，单位为度。**TE** 为归一化坐标中的平移误差，乘以当次输出的尺度可换算回原坐标单位。
- **RR** 为同时满足 RE < 15° 和 TE < 0.10 的试验比例。默认 5 次重复对应 20 个百分点的分辨率。单次试跑仅用于检查流程。
- [数据加载器](real_data_loader.py) 对两站统一减去质心并除以尺度。原始变换为 `y = R x + t` 时，归一化平移为 `(R c + t - c) / s`，其中 `c` 为联合质心，`s` 为包围盒对角线长度的一半。若使用已对齐数据，程序假设两站共用坐标系。
- [评估代码](evaluator.py) 计算误差与成功率，[绘图代码](visualizer.py) 保存结果。[原课程记录](https://github.com/collyer-wang/Matrix-Computation-and-Optimization/blob/18017f818d28bc3e76b281fdf47d2e7f4ef076c3/README.md) 保留了当时的实验观察。归一化和采样逻辑修正后，定量结论需要用原始数据重新测量。
