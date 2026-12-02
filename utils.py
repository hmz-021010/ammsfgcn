import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F


def common_loss(emb1, emb2):
    emb1 = F.normalize(emb1 - emb1.mean(dim=0, keepdim=True), p=2, dim=1)
    emb2 = F.normalize(emb2 - emb2.mean(dim=0, keepdim=True), p=2, dim=1)
    cov1 = emb1 @ emb1.t()
    cov2 = emb2 @ emb2.t()
    return ((cov1 - cov2) ** 2).mean()


def loss_dependence(emb1, emb2, dim):
    center = torch.eye(dim, device=emb1.device, dtype=emb1.dtype)
    center = center - 1 / dim
    rk1 = center @ (emb1 @ emb1.t())
    rk2 = center @ (emb2 @ emb2.t())
    return torch.trace(rk1 @ rk2)


def accuracy(output, labels):
    return (output.argmax(dim=1) == labels).double().mean()


def load_data(config):
    features = np.loadtxt(config.feature_path, dtype=float)
    labels = np.loadtxt(config.label_path, dtype=np.int64)
    train = np.loadtxt(config.train_path, dtype=np.int64, ndmin=1)
    test = np.loadtxt(config.test_path, dtype=np.int64, ndmin=1)
    return (
        torch.from_numpy(features.astype(np.float32)),
        torch.from_numpy(labels),
        torch.from_numpy(train),
        torch.from_numpy(test),
    )


def load_graph(path, n):
    edges = np.genfromtxt(path, dtype=np.int32, ndmin=2)
    adj = sp.coo_matrix(
        (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
        shape=(n, n),
        dtype=np.float32,
    )
    adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
    adj = adj + sp.eye(n)
    inverse_degree = np.power(np.asarray(adj.sum(axis=1)), -1).ravel()
    adj = (sp.diags(inverse_degree) @ adj).tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((adj.row, adj.col)).astype(np.int64))
    values = torch.from_numpy(adj.data)
    return torch.sparse_coo_tensor(indices, values, adj.shape)
