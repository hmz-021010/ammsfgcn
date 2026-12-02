import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import GCN
from models_clean import EmbeddingFeatureGraphFusion, MultiHeadViewAttention


class FeatureGraphDepthEncoder(nn.Module):
    def __init__(self, nfeat, hidden_dim, depth_k=3, fusion="node_attention", dropout=0.0):
        super(FeatureGraphDepthEncoder, self).__init__()
        if depth_k <= 0:
            raise ValueError("depth_k must be positive")
        if fusion not in ["node_attention", "mean"]:
            raise ValueError("feat depth fusion must be node_attention or mean")
        self.depth_k = int(depth_k)
        self.fusion = fusion
        self.dropout = float(dropout)
        self.project = nn.Linear(nfeat, hidden_dim)
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        ) if fusion == "node_attention" else None
        self.last_depth_alpha = None

    def forward(self, x, adj):
        h0 = F.relu(self.project(x))
        h0 = F.dropout(h0, self.dropout, training=self.training)
        propagated = []
        current = h0
        for _ in range(self.depth_k):
            current = torch.spmm(adj, current) if adj.is_sparse else torch.mm(adj, current)
            propagated.append(current)
        stack = torch.stack(propagated, dim=1)
        if self.fusion == "mean":
            alpha = torch.full(
                (stack.size(0), self.depth_k),
                1.0 / float(self.depth_k),
                device=stack.device,
                dtype=stack.dtype,
            )
        else:
            score = self.score(stack).squeeze(-1)
            alpha = torch.softmax(score, dim=1)
        fused = (stack * alpha.unsqueeze(-1)).sum(dim=1)
        self.last_depth_alpha = alpha
        return fused, alpha


class CleanEMFGFeatureDepthAMGCN(nn.Module):
    def __init__(self, nfeat, nclass, nhid1, nhid2, n, dropout, num_feature_graphs,
                 mf_fusion="node_attention", mf_share_encoder=True,
                 view_heads=2, view_head_merge="mean",
                 feat_depth_k=3, feat_depth_fusion="node_attention",
                 feat_depth_apply_common=False):
        super(CleanEMFGFeatureDepthAMGCN, self).__init__()
        if num_feature_graphs < 1:
            raise ValueError("num_feature_graphs must be positive")
        self.num_feature_graphs = int(num_feature_graphs)
        self.mf_fusion = mf_fusion
        self.mf_share_encoder = bool(mf_share_encoder)
        self.view_heads = int(view_heads)
        self.view_head_merge = view_head_merge
        self.feat_depth_k = int(feat_depth_k)
        self.feat_depth_fusion = feat_depth_fusion
        self.feat_depth_apply_common = bool(feat_depth_apply_common)

        self.SGCN1 = GCN(nfeat, nhid1, nhid2, dropout)
        if self.mf_share_encoder:
            self.SGCN2 = FeatureGraphDepthEncoder(
                nfeat, nhid2, depth_k=feat_depth_k,
                fusion=feat_depth_fusion, dropout=dropout
            )
            self.SGCN2_list = None
        else:
            self.SGCN2 = None
            self.SGCN2_list = nn.ModuleList([
                FeatureGraphDepthEncoder(
                    nfeat, nhid2, depth_k=feat_depth_k,
                    fusion=feat_depth_fusion, dropout=dropout
                )
                for _ in range(self.num_feature_graphs)
            ])
        self.CGCN = GCN(nfeat, nhid1, nhid2, dropout)
        self.feature_fusion = EmbeddingFeatureGraphFusion(
            nhid2, self.num_feature_graphs, fusion_mode=mf_fusion, dropout=dropout
        )
        self.common_feature_fusion = EmbeddingFeatureGraphFusion(
            nhid2, self.num_feature_graphs, fusion_mode=mf_fusion, dropout=dropout
        )
        if self.feat_depth_apply_common:
            self.common_depth_encoder = FeatureGraphDepthEncoder(
                nfeat, nhid2, depth_k=feat_depth_k,
                fusion=feat_depth_fusion, dropout=dropout
            )
        else:
            self.common_depth_encoder = None
        self.view_attention = MultiHeadViewAttention(
            nhid2, num_heads=view_heads, merge=view_head_merge
        )
        self.MLP = nn.Sequential(
            nn.Linear(nhid2, nclass),
            nn.LogSoftmax(dim=1),
        )

        self.last_depth_alpha = None
        self.last_mf_alpha = None
        self.last_common_mf_alpha = None
        self.last_view_att = None
        self.last_view_att_heads = None
        self.last_att = None

    def _feature_embedding(self, x, fadj, index):
        if self.mf_share_encoder:
            return self.SGCN2(x, fadj)
        return self.SGCN2_list[index](x, fadj)

    def forward(self, x, sadj, fadj_bank):
        if fadj_bank is None or len(fadj_bank) != self.num_feature_graphs:
            got = 0 if fadj_bank is None else len(fadj_bank)
            raise ValueError("expected {} feature graphs, got {}".format(self.num_feature_graphs, got))
        emb1 = self.SGCN1(x, sadj)
        com1 = self.CGCN(x, sadj)

        feature_outputs = []
        common_outputs = []
        depth_alpha_items = []
        for index, fadj in enumerate(fadj_bank):
            feature_embedding, depth_alpha = self._feature_embedding(x, fadj, index)
            feature_outputs.append(feature_embedding)
            depth_alpha_items.append(depth_alpha)
            if self.feat_depth_apply_common:
                common_embedding, _ = self.common_depth_encoder(x, fadj)
                common_outputs.append(common_embedding)
            else:
                common_outputs.append(self.CGCN(x, fadj))

        emb2, mf_alpha = self.feature_fusion(feature_outputs)
        com2, common_mf_alpha = self.common_feature_fusion(common_outputs)
        xcom = (com1 + com2) / 2
        emb, att, att_heads = self.view_attention(emb1, emb2, xcom)
        output = self.MLP(emb)

        self.last_depth_alpha = torch.stack(depth_alpha_items, dim=1)
        self.last_mf_alpha = mf_alpha
        self.last_common_mf_alpha = common_mf_alpha
        self.last_view_att = att
        self.last_view_att_heads = att_heads
        self.last_att = att
        return output, att, emb1, com1, com2, emb2, emb
