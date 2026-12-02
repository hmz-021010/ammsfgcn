import torch
import torch.nn as nn
import torch.nn.functional as F

from models import GCN


class EmbeddingFeatureGraphFusion(nn.Module):
    def __init__(self, hidden_dim, num_graphs, fusion_mode="node_attention", dropout=0.0):
        super(EmbeddingFeatureGraphFusion, self).__init__()
        if fusion_mode not in ["mean", "graph_attention", "node_attention"]:
            raise ValueError("fusion_mode must be mean, graph_attention, or node_attention")
        if num_graphs < 1:
            raise ValueError("num_graphs must be positive")
        self.hidden_dim = int(hidden_dim)
        self.num_graphs = int(num_graphs)
        self.fusion_mode = fusion_mode
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1, bias=False),
        ) if fusion_mode != "mean" else None
        self.last_alpha = None

    def forward(self, embeddings):
        if embeddings is None or len(embeddings) != self.num_graphs:
            got = 0 if embeddings is None else len(embeddings)
            raise ValueError("expected {} graph embeddings, got {}".format(self.num_graphs, got))
        stack = torch.stack(embeddings, dim=1)
        if self.fusion_mode == "mean":
            alpha = torch.full(
                (self.num_graphs,),
                1.0 / float(self.num_graphs),
                device=stack.device,
                dtype=stack.dtype,
            )
            fused = stack.mean(dim=1)
        elif self.fusion_mode == "graph_attention":
            graph_summary = stack.mean(dim=0)
            score = self.score(graph_summary).view(self.num_graphs)
            alpha = torch.softmax(score, dim=0)
            fused = (stack * alpha.view(1, self.num_graphs, 1)).sum(dim=1)
        else:
            score = self.score(stack).squeeze(-1)
            alpha = torch.softmax(score, dim=1)
            fused = (stack * alpha.unsqueeze(-1)).sum(dim=1)
        self.last_alpha = alpha
        return fused, alpha


class MultiHeadViewAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads=2, merge="mean", att_hidden=16):
        super(MultiHeadViewAttention, self).__init__()
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if merge not in ["mean", "embedding_mean"]:
            raise ValueError("view head merge must be mean or embedding_mean")
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.merge = merge
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, att_hidden),
                nn.Tanh(),
                nn.Linear(att_hidden, 1, bias=False),
            )
            for _ in range(self.num_heads)
        ])
        self.last_view_att = None
        self.last_view_att_heads = None

    def forward(self, z_t, z_f, z_c):
        views = torch.stack([z_t, z_f, z_c], dim=1)
        head_att = []
        head_emb = []
        for head in self.heads:
            score = head(views).squeeze(-1)
            att = torch.softmax(score, dim=1)
            head_att.append(att)
            head_emb.append((views * att.unsqueeze(-1)).sum(dim=1))
        att_heads = torch.stack(head_att, dim=1)
        if self.merge == "embedding_mean":
            fused = torch.stack(head_emb, dim=1).mean(dim=1)
            att = att_heads.mean(dim=1)
        else:
            att = att_heads.mean(dim=1)
            fused = (views * att.unsqueeze(-1)).sum(dim=1)
        self.last_view_att = att
        self.last_view_att_heads = att_heads
        return fused, att, att_heads


class CleanEMFGAMGCN(nn.Module):
    def __init__(self, nfeat, nclass, nhid1, nhid2, n, dropout, num_feature_graphs,
                 mf_fusion="node_attention", mf_share_encoder=True,
                 view_heads=2, view_head_merge="mean"):
        super(CleanEMFGAMGCN, self).__init__()
        if num_feature_graphs < 1:
            raise ValueError("num_feature_graphs must be positive")
        self.num_feature_graphs = int(num_feature_graphs)
        self.mf_fusion = mf_fusion
        self.mf_share_encoder = bool(mf_share_encoder)
        self.view_heads = int(view_heads)
        self.view_head_merge = view_head_merge

        self.SGCN1 = GCN(nfeat, nhid1, nhid2, dropout)
        if self.mf_share_encoder:
            self.SGCN2 = GCN(nfeat, nhid1, nhid2, dropout)
            self.SGCN2_list = None
        else:
            self.SGCN2 = None
            self.SGCN2_list = nn.ModuleList([
                GCN(nfeat, nhid1, nhid2, dropout) for _ in range(self.num_feature_graphs)
            ])
        self.CGCN = GCN(nfeat, nhid1, nhid2, dropout)
        self.feature_fusion = EmbeddingFeatureGraphFusion(
            nhid2, self.num_feature_graphs, fusion_mode=mf_fusion, dropout=dropout
        )
        self.common_feature_fusion = EmbeddingFeatureGraphFusion(
            nhid2, self.num_feature_graphs, fusion_mode=mf_fusion, dropout=dropout
        )
        self.view_attention = MultiHeadViewAttention(
            nhid2, num_heads=view_heads, merge=view_head_merge
        )
        self.MLP = nn.Sequential(
            nn.Linear(nhid2, nclass),
            nn.LogSoftmax(dim=1),
        )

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
        for index, fadj in enumerate(fadj_bank):
            feature_outputs.append(self._feature_embedding(x, fadj, index))
            common_outputs.append(self.CGCN(x, fadj))

        emb2, mf_alpha = self.feature_fusion(feature_outputs)
        com2, common_mf_alpha = self.common_feature_fusion(common_outputs)
        xcom = (com1 + com2) / 2
        emb, att, att_heads = self.view_attention(emb1, emb2, xcom)
        output = self.MLP(emb)

        self.last_mf_alpha = mf_alpha
        self.last_common_mf_alpha = common_mf_alpha
        self.last_view_att = att
        self.last_view_att_heads = att_heads
        self.last_att = att
        return output, att, emb1, com1, com2, emb2, emb
