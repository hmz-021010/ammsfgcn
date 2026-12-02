import argparse
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from config import Config
from experiment_presets import DATASETS, LABELRATES
from models import SFGCN
from models_clean import CleanEMFGAMGCN
from models_clean_depth import CleanEMFGFeatureDepthAMGCN
from models_clean_depth_viewfloor import FeatureDepthViewFloorCleanEMFGAMGCN
from models_clean_topology_residual import CleanEMFGFeatureDepthTopologyResidualAMGCN
from models_clean_viewfloor import FeatureCommonFloorCleanEMFGAMGCN
from topo_dropedge import dropedge_sparse_adj
from utils import accuracy, common_loss, load_data, load_graph, loss_dependence


ROOT = Path(__file__).resolve().parent
GRAPH_BANK = ("c2", "c3", "c5", "c7", "c9", "e2", "e3", "e5", "e7", "e9")
MODELS = {
    "clean_emfg": CleanEMFGAMGCN,
    "clean_emfg_feat_depth": CleanEMFGFeatureDepthAMGCN,
    "clean_emfg_viewfloor": FeatureCommonFloorCleanEMFGAMGCN,
    "clean_emfg_feat_depth_viewfloor": FeatureDepthViewFloorCleanEMFGAMGCN,
    "clean_emfg_feat_depth_topo_res": CleanEMFGFeatureDepthTopologyResidualAMGCN,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train an AMMSF-GCN main experiment.")
    parser.add_argument("-d", "--dataset", type=str.lower, choices=DATASETS, required=True)
    parser.add_argument("-l", "--labelrate", type=int, choices=LABELRATES, required=True)
    parser.add_argument("--model", choices=("baseline", *MODELS), default="baseline")
    parser.add_argument("--gpu", default=os.environ.get("AMGCN_GPU"), help="CUDA index or cpu")
    parser.add_argument("--seed", type=int, help="Override the training seed")
    parser.add_argument("--epochs", type=int, help="Override the configured epoch count")
    parser.add_argument("--mf-graphs", default="full", help="full or comma-separated graph names")
    parser.add_argument(
        "--mf-fusion", choices=("mean", "graph_attention", "node_attention"),
        default="node_attention",
    )
    parser.add_argument("--mf-share-encoder", type=int, choices=(0, 1), default=1)
    parser.add_argument("--view-heads", type=int, default=2)
    parser.add_argument("--view-head-merge", choices=("mean", "embedding_mean"), default="mean")
    parser.add_argument("--feat-depth-k", type=int, default=3)
    parser.add_argument("--feat-depth-fusion", choices=("node_attention", "mean"), default="node_attention")
    parser.add_argument("--feat-depth-apply-common", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--view-floor-type", choices=("feature_common", "feature_biased", "custom_q"),
        default="feature_common",
    )
    parser.add_argument("--view-floor-eps", type=float, default=0.0)
    parser.add_argument("--view-floor-q-feature", type=float)
    parser.add_argument("--view-floor-q-common", type=float)
    parser.add_argument("--topology-residual", type=int, choices=(0, 1), default=0)
    parser.add_argument("--topology-residual-lambda", type=float, default=0.0)
    parser.add_argument("--topo-dropedge-p", type=float, default=0.0)
    args = parser.parse_args()
    args.dataset = DATASETS[args.dataset]
    if not 0.0 <= args.topo_dropedge_p < 1.0:
        parser.error("--topo-dropedge-p must be in [0, 1)")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.view_heads < 1 or args.feat_depth_k < 1:
        parser.error("--view-heads and --feat-depth-k must be positive")
    graph_spec = args.mf_graphs.strip().lower()
    args.graph_names = GRAPH_BANK if graph_spec == "full" else tuple(
        name.strip() for name in graph_spec.split(",")
    )
    if args.model != "baseline":
        graph_dir = ROOT / "data" / args.dataset / "knn"
        available = {path.stem for path in graph_dir.glob("*.txt")}
        missing = set(args.graph_names) - available
        if missing:
            parser.error(f"feature graphs unavailable for {args.dataset}: {', '.join(sorted(missing))}")
    return args


def select_device(gpu, no_cuda):
    if no_cuda or (gpu is not None and gpu.lower() == "cpu") or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda" if gpu is None else f"cuda:{gpu}")


def build_model(args, config, device):
    model_options = dict(
        nfeat=config.fdim, nhid1=config.nhid1, nhid2=config.nhid2,
        nclass=config.class_num, n=config.n, dropout=config.dropout,
    )
    if args.model == "baseline":
        graph = load_graph(f"{config.featuregraph_path}{config.k}.txt", config.n)
        return SFGCN(**model_options).to(device), graph.to(device)

    graphs = [
        load_graph(config.featuregraph_path.with_name(f"{name}.txt"), config.n).to(device)
        for name in args.graph_names
    ]
    model_options.update(
        num_feature_graphs=len(graphs), mf_fusion=args.mf_fusion,
        mf_share_encoder=bool(args.mf_share_encoder), view_heads=args.view_heads,
        view_head_merge=args.view_head_merge,
    )
    if "feat_depth" in args.model:
        model_options.update(
            feat_depth_k=args.feat_depth_k, feat_depth_fusion=args.feat_depth_fusion,
            feat_depth_apply_common=bool(args.feat_depth_apply_common),
        )
    if "viewfloor" in args.model:
        model_options.update(
            view_floor_type=args.view_floor_type, view_floor_eps=args.view_floor_eps,
            view_floor_q_feature=args.view_floor_q_feature, view_floor_q_common=args.view_floor_q_common,
        )
    if args.model == "clean_emfg_feat_depth_topo_res":
        model_options.update(
            topology_residual=bool(args.topology_residual),
            topology_residual_lambda=args.topology_residual_lambda,
        )
    return MODELS[args.model](**model_options).to(device), graphs


def main():
    args = parse_args()
    config = Config(ROOT / "config" / f"{args.labelrate}{args.dataset}.ini")
    device = select_device(args.gpu, config.no_cuda)
    seed = config.seed if args.seed is None else args.seed
    if args.seed is not None or not config.no_seed:
        np.random.seed(seed)
        torch.manual_seed(seed)
    epochs = config.epochs if args.epochs is None else args.epochs
    features, labels, train, test = (value.to(device) for value in load_data(config))
    sadj = load_graph(config.structgraph_path, config.n).to(device)
    model, fadj = build_model(args, config, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    print(f"{args.dataset} | {args.model} | {device} | train={len(train)} test={len(test)}")
    test_labels = labels[test]
    best_acc = -1.0
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        sadj_train = dropedge_sparse_adj(sadj, p=args.topo_dropedge_p)
        output, _, emb1, com1, com2, emb2, _ = model(features, sadj_train, fadj)
        loss = F.nll_loss(output[train], labels[train])
        if config.beta:
            dependence = (loss_dependence(emb1, com1, config.n) + loss_dependence(emb2, com2, config.n)) / 2
            loss = loss + config.beta * dependence
        if config.theta:
            loss = loss + config.theta * common_loss(com1, com2)
        train_acc = accuracy(output[train], labels[train]).item()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            test_output = model(features, sadj, fadj)[0][test]
            test_acc = accuracy(test_output, test_labels).item()
            macro_f1 = f1_score(
                test_labels.cpu().numpy(), test_output.argmax(dim=1).cpu().numpy(),
                average="macro", zero_division=0,
            )
        print(
            f"e:{epoch} ltr: {loss.item():.4f} atr: {train_acc:.4f} "
            f"ate: {test_acc:.4f} f1te:{macro_f1:.4f}"
        )
        if test_acc >= best_acc:
            best_epoch, best_acc, best_f1 = epoch, test_acc, macro_f1
    print(f"epoch:{best_epoch} acc_max: {best_acc:.4f} f1_max: {best_f1:.4f}")


if __name__ == "__main__":
    main()
