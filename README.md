# 图异常检测融合模型

模型共享一个图自编码器，将直接重构误差与 H-only 流模型生成参考的重构误差结合。评分时根据图结构、节点特征和两路排名的相关性选择平滑、方向和混合权重，并使用潜空间高通残差及边特征差异。训练和推理不读取异常标签。

核心实现见 [fusion.py](fusion.py)、[edge.py](edge.py) 和 [extract.py](extract.py)。[predict.py](predict.py) 定义完整模型、两个父模型、11 项消融及补充对照。

## 单图训练

建议使用 Python 3.11 和支持 CUDA 的 PyTorch。以下示例在仓库根目录执行，使用 CUDA 12.8 对应的 PyTorch 安装源。其他环境请安装适合本机的 CUDA 版本。

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python sources/ziqia/prepare.py --datasets books
python run.py books 0 --mode train --out demo
```

首次运行请显式指定 `--mode train`。输出目录为 `demo/train/books_s0/`，重复实验请使用新的输出目录。读取融合分数的示例为

```python
import numpy as np
with np.load("demo/train/books_s0/fusion.npz") as result:
    scores = result["score"]
print(scores.shape, scores.argsort()[-10:][::-1])
```

排名靠前的节点具有较高的异常分数。同目录的 `books_s0.npz` 还包含所有对照的逐节点分数。默认的 `--mode cached` 需要本地已有 `refit/` 中间量，`--mode weights` 需要 [infer.py](infer.py) 所述的 `weights/` 检查点。

## 全部 15 张图和五个种子

[图注册表](sources/ziqia/datasets.json) 记录输入和标签的校验信息。[数据说明](sources/detector/data/SOURCES.md) 列出数据来源，[训练配置](sources/detector/configs/effective_parameters.csv) 列出各图的参数。种子为 0、1、2、3、42。

T-Finance 转换需要 DGL，可在 Python 3.11 环境中使用 `dgl==1.1.3`。先查看需手动获取的文件名和来源，按原发布规则取得 T-Finance 和 Elliptic 文件，放在 `raw/` 下。

```sh
python sources/ziqia/prepare.py --datasets tfinance elliptic --sources
python sources/ziqia/prepare.py --source-dir raw
```

准备过程校验图、标签和节点顺序。对每张图和每个种子分别调用一次训练程序，每次启动独立进程。以下 Python 脚本从仓库根目录执行。

```python
import subprocess
import sys
from sources.ziqia.data import GRAPHS, SEEDS

for graph in GRAPHS:
    for seed in SEEDS:
        subprocess.run([sys.executable, "train.py", graph, str(seed)], check=True)
```

完整训练结束后运行以下命令，从 `refit/` 的中间量计算所有分支，再按相同的标签掩码评估。

```sh
python predict.py --runs refit
python evaluate.py --runs refit
```

每次新训练需使用未占用的检查点目录。评估会在 `results/` 下生成逐种子指标、分图均值、种子宏均值、配对消融和分支诊断。AUROC 和 AP 均按百分数计算，仅评价标签为 0 或 1 的节点。宏均值对 15 张图等权，区间由按图配对重采样得到。

## 文件说明

- [train.py](train.py) 拟合 AE 和 H-only 流并导出配对读出。[matched.py](matched.py) 和 [evaluate_matched.py](evaluate_matched.py) 用于有本地权重时比较不同参考端点。
- [sources/](sources/) 保留两个父版本、残差处理和各自的许可文件。父版本会校验源文件与配置的 SHA-256，检出时应保留原始行尾。
- [evaluate.py](evaluate.py) 默认仅评估本轮训练。可选的 `--with-archives` 需要本地历史父模型和外部基线归档。[tables.py](tables.py)、[report_html.py](report_html.py)、[verify.py](verify.py) 和开发分析脚本面向具备完整历史记录、配对复核及双组结果的实验环境。
- 仓库发布源码和配置。原始图、评价标签、预训练权重、运行缓存、服务器配置和实验结果未随代码发布。
