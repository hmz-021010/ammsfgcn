import torch
import torch.nn as nn

from models import GCN
from models_clean import EmbeddingFeatureGraphFusion


class FeatureCommonFloorMultiHeadViewAttention(nn.Module):
    """Diagnostic three-view attention with a post-softmax feature/common floor."""

    FLOOR_PRIORS = {
        "feature_common": (0.0, 0.5, 0.5),
        "feature_biased": (0.0, 0.7, 0.3),
    }

    def __init__(self, hidden_dim, num_heads=2, merge="mean", att_hidden=16,
                 view_floor_eps=0.0, view_floor_type="feature_common",
                 view_floor_q_feature=None, view_floor_q_common=None):
        super(FeatureCommonFloorMultiHeadViewAttention, self).__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if merge not in ["mean", "embedding_mean"]:
            raise ValueError("view head merge must be mean or embedding_mean")
        if view_floor_eps < 0.0 or view_floor_eps > 1.0:
            raise ValueError("view_floor_eps must be in [0, 1]")
        if view_floor_type not in list(self.FLOOR_PRIORS.keys()) + ["custom_q"]:
            raise ValueError("unsupported view_floor_type: {}".format(view_floor_type))
        if view_floor_type == "custom_q":
            if view_floor_q_feature is None or view_floor_q_common is None:
                raise ValueError("custom_q requires view_floor_q_feature and view_floor_q_common")
            q_feature = float(view_floor_q_feature)
            q_common = float(view_floor_q_common)
            if q_feature < 0.0 or q_common < 0.0:
                raise ValueError("custom q values must be non-negative")
            if abs((q_feature + q_common) - 1.0) > 1e-6:
                raise ValueError("custom q requires q_feature + q_common = 1")
            floor_q = (0.0, q_feature, q_common)
        else:
            floor_q = self.FLOOR_PRIORS[view_floor_type]
        self.num_heads = int(num_heads)
        self.merge = merge
        self.view_floor_eps = float(view_floor_eps)
        self.view_floor_type = view_floor_type
        self.register_buffer("view_floor_q", torch.tensor(floor_q))
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim, att_hidden), nn.Tanh(), nn.Linear(att_hidden, 1, bias=False))
            for _ in range(self.num_heads)
        ])
        self.last_view_att = None
        self.last_view_att_heads = None
        self.last_raw_view_att = None

    def _apply_floor(self, att):
        if self.view_floor_eps == 0.0:
            return att
        q = self.view_floor_q.to(device=att.device, dtype=att.dtype)
        return (1.0 - self.view_floor_eps) * att + self.view_floor_eps * q.unsqueeze(0)

    def forward(self, z_t, z_f, z_c):
        # Original order: topology=emb1, feature=emb2, common=xcom.
        views = torch.stack([z_t, z_f, z_c], dim=1)
        raw_heads, floor_heads, head_emb = [], [], []
        for head in self.heads:
            raw_att = torch.softmax(head(views).squeeze(-1), dim=1)
            att = self._apply_floor(raw_att)
            raw_heads.append(raw_att)
            floor_heads.append(att)
            head_emb.append((views * att.unsqueeze(-1)).sum(dim=1))
        raw_att_heads = torch.stack(raw_heads, dim=1)
        att_heads = torch.stack(floor_heads, dim=1)
        if self.merge == "embedding_mean":
            fused = torch.stack(head_emb, dim=1).mean(dim=1)
            att = att_heads.mean(dim=1)
        else:
            att = att_heads.mean(dim=1)
            fused = (views * att.unsqueeze(-1)).sum(dim=1)
        self.last_raw_view_att = raw_att_heads.mean(dim=1)
        self.last_view_att = att
        self.last_view_att_heads = att_heads
        return fused, att, att_heads


class FeatureCommonFloorCleanEMFGAMGCN(nn.Module):
    """Isolated CleanEMFG base/no-feature-depth diagnostic model."""

    def __init__(self, nfeat, nclass, nhid1, nhid2, n, dropout, num_feature_graphs,
                 mf_fusion="node_attention", mf_share_encoder=True,
                 view_heads=2, view_head_merge="mean", view_floor_eps=0.0,
                 view_floor_type="feature_common", view_floor_q_feature=None,
                 view_floor_q_common=None):
        super(FeatureCommonFloorCleanEMFGAMGCN, self).__init__()
        if num_feature_graphs < 1:
            raise ValueError("num_feature_graphs must be positive")
        self.num_feature_graphs = int(num_feature_graphs)
        self.mf_share_encoder = bool(mf_share_encoder)
        self.view_floor_eps = float(view_floor_eps)
        self.view_floor_type = view_floor_type
        self.SGCN1 = GCN(nfeat, nhid1, nhid2, dropout)
        if self.mf_share_encoder:
            self.SGCN2, self.SGCN2_list = GCN(nfeat, nhid1, nhid2, dropout), None
        else:
            self.SGCN2 = None
            self.SGCN2_list = nn.ModuleList([GCN(nfeat, nhid1, nhid2, dropout) for _ in range(self.num_feature_graphs)])
        self.CGCN = GCN(nfeat, nhid1, nhid2, dropout)
        self.feature_fusion = EmbeddingFeatureGraphFusion(nhid2, self.num_feature_graphs, fusion_mode=mf_fusion, dropout=dropout)
        self.common_feature_fusion = EmbeddingFeatureGraphFusion(nhid2, self.num_feature_graphs, fusion_mode=mf_fusion, dropout=dropout)
        self.view_attention = FeatureCommonFloorMultiHeadViewAttention(
            nhid2, num_heads=view_heads, merge=view_head_merge,
            view_floor_eps=view_floor_eps, view_floor_type=view_floor_type,
            view_floor_q_feature=view_floor_q_feature,
            view_floor_q_common=view_floor_q_common
        )
        self.MLP = nn.Sequential(nn.Linear(nhid2, nclass), nn.LogSoftmax(dim=1))
        self.last_mf_alpha = self.last_common_mf_alpha = None
        self.last_view_att = self.last_view_att_heads = self.last_att = self.last_raw_view_att = None

    def _feature_embedding(self, x, fadj, index):
        return self.SGCN2(x, fadj) if self.mf_share_encoder else self.SGCN2_list[index](x, fadj)

    def forward(self, x, sadj, fadj_bank):
        if fadj_bank is None or len(fadj_bank) != self.num_feature_graphs:
            raise ValueError("expected {} feature graphs, got {}".format(self.num_feature_graphs, 0 if fadj_bank is None else len(fadj_bank)))
        emb1, com1 = self.SGCN1(x, sadj), self.CGCN(x, sadj)
        feature_outputs, common_outputs = [], []
        for index, fadj in enumerate(fadj_bank):
            feature_outputs.append(self._feature_embedding(x, fadj, index))
            common_outputs.append(self.CGCN(x, fadj))
        emb2, mf_alpha = self.feature_fusion(feature_outputs)
        com2, common_mf_alpha = self.common_feature_fusion(common_outputs)
        xcom = (com1 + com2) / 2
        emb, att, att_heads = self.view_attention(emb1, emb2, xcom)
        self.last_mf_alpha, self.last_common_mf_alpha = mf_alpha, common_mf_alpha
        self.last_view_att, self.last_view_att_heads, self.last_att = att, att_heads, att
        self.last_raw_view_att = self.view_attention.last_raw_view_att
        return self.MLP(emb), att, emb1, com1, com2, emb2, emb
