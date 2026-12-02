# ammsfgcn

AMMSF-GCN 的主实验复现代码。提供 ACM、BlogCatalog、Citeseer、Flickr 和 UAI 的数据、固定训练与测试划分、模型源码及训练配置。每个数据集包含每类 20、40、60 个训练标签的设置，共 15 组实验，可从头训练。

## 下载与安装

```bash
git clone https://github.com/hmz-021010/ammsfgcn.git
cd ammsfgcn
python -m pip install -r requirements.txt
```

验证环境为 Windows、Python 3.9.1 和 PyTorch 2.5.1。若 Windows 或 Linux 使用 NVIDIA CUDA 12.1，可先安装对应的 PyTorch，再安装其余依赖。[PyTorch 安装文档](https://pytorch.org/get-started/previous-versions/#v251)

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## 运行主实验

在项目根目录执行。推荐使用 CUDA 跑 Flickr 和 BlogCatalog。CPU 也可运行，将命令中的 `--gpu 0` 改为 `--gpu cpu` 即可。

先用一轮训练检查安装，再执行完整实验。

```bash
python reproduce.py -d acm -l 20 --gpu cpu --epochs 1
python reproduce.py --gpu 0
```

按数据集选择。省略 `-l` 时，该数据集的三个标签设置都会运行。

```bash
python reproduce.py -d acm --gpu 0
python reproduce.py -d blogcatalog --gpu 0
python reproduce.py -d citeseer --gpu 0
python reproduce.py -d flickr --gpu 0
python reproduce.py -d uai --gpu 0
```

按标签设置选择，或打印完整的底层训练命令。

```bash
python reproduce.py -d flickr -l 40 --gpu 0
python reproduce.py -d acm blogcatalog -l 20 60 --gpu 0
python reproduce.py --dry-run
```

`reproduce.py` 从 [experiment_presets.py](experiment_presets.py) 读取每组实验的模型、特征图和超参数，并调用 [main.py](main.py)。完整训练使用 [config/](config/) 的 epoch 数与种子，随包配置默认种子为 123。需要重跑其他种子时可传入 `--seed`。训练结束后，每个实例的日志和汇总 `summary.csv` 会写入 `results/main-*/`，也可用 `--output` 指定一个新目录。

## 数据与实验配置

| 数据集 | 节点数 | 类别数 | 每个设置的测试节点数 | 20 / 40 / 60 标签设置的训练轮数 |
| --- | ---: | ---: | ---: | --- |
| ACM | 3,025 | 3 | 1,000 | 20 / 20 / 50 |
| BlogCatalog | 5,196 | 6 | 1,000 | 40 / 40 / 40 |
| Citeseer | 3,327 | 6 | 1,000 | 55 / 50 / 50 |
| Flickr | 7,575 | 9 | 1,000 | 70 / 70 / 70 |
| UAI | 3,067 | 19 | 1,000 | 70 / 100 / 100 |

[data/](data/) 中的每个数据集包含拓扑边、节点特征和标签、三个划分，以及实验实际使用的预计算特征图。训练脚本直接读取 `.feature.gz`。特征图的 `c` 和 `e` 分别代表余弦相似度与欧氏距离。

模型源码在 `models*.py`，图卷积层在 `layers.py`。ACM 使用多特征图融合，BlogCatalog、UAI 和 Flickr 使用动态特征深度配置，Citeseer 20/40 使用视图权重下限配置。Flickr 40 启用了拓扑残差，系数为 0.14。

## 结果口径

日志逐轮记录训练损失、训练准确率、测试准确率与 Macro-F1。汇总取**测试准确率最高的轮次**及该轮的 Macro-F1。轮次从 0 开始，准确率并列时取较晚的一轮。数值为 0–1，硬件和软件版本可能影响结果。

本包按原工程现有的主实验命令启用训练期拓扑 DropEdge。原工程还有使用跨分支同步 DropEdge 的历史结果，其配置与本包中的拓扑 DropEdge 不同。

## 来源

AM-GCN 基线及基准数据来源见原论文和上游项目。仓库附有基线的原始 MIT 声明。[AM-GCN, KDD 2020](https://doi.org/10.1145/3394486.3403177) · [上游代码与数据](https://github.com/BUPT-GAMMA/AM-GCN) · [上游许可声明](LICENSE-AM-GCN)
