# AM-GCN with Multi-Feature Graph Fusion

This package reproduces selected semi-supervised node classification experiments on ACM and BlogCatalog. It includes the AM-GCN baseline, an embedding-level multi-feature graph model with multi-head view attention, and its dynamic feature-depth variant.

## Install

Use a fresh Python environment. The reference runs used Python 3.9.1 and the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
```

For the reference NVIDIA CUDA 12.1 build on Windows or Linux, install PyTorch with the command below before installing the requirements. [PyTorch installation options](https://pytorch.org/get-started/previous-versions/#v251)

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

## Reproduce the experiments

Run these commands from the repository root. Each command trains from scratch with seed 123 and a fixed split of 20 labeled training nodes per class.

### ACM

```bash
python main.py -d acm -l 20 --model baseline --seed 123 --gpu cpu
python main.py -d acm -l 20 --model clean_emfg --mf-graphs full --view-heads 2 --seed 123 --gpu cpu
```

### BlogCatalog

```bash
python main.py -d BlogCatalog -l 20 --model baseline --seed 123 --gpu 0
python main.py -d BlogCatalog -l 20 --model clean_emfg_feat_depth --mf-graphs full --view-heads 8 --feat-depth-k 3 --seed 123 --gpu 0
```

Use `--gpu cpu` on a CPU-only machine. Add `--epochs 1` to check the installation with one training epoch. Full runs use 20 epochs for ACM and 40 for BlogCatalog, as set in `config/`.

## Metrics

Each epoch prints training loss, training accuracy, test accuracy and test macro-F1. The final line reports the highest test accuracy and the macro-F1 from the same epoch. Epoch numbering starts at zero, and ties use the later epoch. This follows the original local experiment's test-peak reporting protocol. Results can vary with the hardware and PyTorch build.

The following single-seed results were measured on Windows with PyTorch 2.5.1+cu121.

| Dataset | Model | Device | Epoch | Accuracy | Macro-F1 |
| --- | --- | --- | ---: | ---: | ---: |
| ACM | `baseline` | CPU | 11 | 0.9080 | 0.9073 |
| ACM | `clean_emfg` | CPU | 6 | 0.9150 | 0.9141 |
| BlogCatalog | `baseline` | RTX 4070 Ti SUPER | 14 | 0.8530 | 0.8458 |
| BlogCatalog | `clean_emfg_feat_depth` | RTX 4070 Ti SUPER | 23 | 0.8890 | 0.8853 |

## Data

| Dataset | Nodes | Classes | Training nodes | Test nodes |
| --- | ---: | ---: | ---: | ---: |
| ACM | 3,025 | 3 | 60 | 1,000 |
| BlogCatalog | 5,196 | 6 | 120 | 1,000 |

Each dataset includes a topology edge list, node labels, node features, the fixed `train20.txt` and `test20.txt` splits, and ten precomputed feature graphs. The topology, labels, features and splits match the upstream AM-GCN archives. The feature files are gzip-compressed and read directly by the training script. The baseline uses the cosine `c5` graph. The full graph bank contains `c2,c3,c5,c7,c9,e2,e3,e5,e7,e9`, where `c` denotes cosine similarity and `e` denotes Euclidean distance.

## Credits

The baseline is adapted from Xiao Wang et al., *AM-GCN: Adaptive Multi-channel Graph Convolutional Networks*, KDD 2020. The original MIT notice accompanies the baseline code. [Paper](https://doi.org/10.1145/3394486.3403177) · [Upstream implementation and datasets](https://github.com/BUPT-GAMMA/AM-GCN) · [Upstream notice](LICENSE-AM-GCN)

The ACM benchmark is credited to *Heterogeneous Graph Attention Network*, and BlogCatalog to *Co-Embedding Attributed Networks*, following the AM-GCN data references. [HAN](https://github.com/Jhy1993/HAN) · [CAN](https://github.com/mengzaiqiao/CAN)
