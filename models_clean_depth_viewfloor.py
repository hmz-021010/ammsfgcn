import torch
import torch.nn as nn

from models import GCN
from models_clean import EmbeddingFeatureGraphFusion
from models_clean_depth import FeatureGraphDepthEncoder
from models_clean_viewfloor import FeatureCommonFloorMultiHeadViewAttention


class FeatureDepthViewFloorCleanEMFGAMGCN(nn.Module):
    """Isolated CleanEMFG feature-depth model with post-softmax view floor."""
    def __init__(self,nfeat,nclass,nhid1,nhid2,n,dropout,num_feature_graphs,mf_fusion="node_attention",mf_share_encoder=True,view_heads=2,view_head_merge="mean",feat_depth_k=3,feat_depth_fusion="node_attention",feat_depth_apply_common=False,view_floor_eps=0.0,view_floor_type="feature_common",view_floor_q_feature=None,view_floor_q_common=None):
        super(FeatureDepthViewFloorCleanEMFGAMGCN,self).__init__()
        if num_feature_graphs<1: raise ValueError("num_feature_graphs must be positive")
        self.num_feature_graphs=int(num_feature_graphs);self.mf_share_encoder=bool(mf_share_encoder);self.feat_depth_k=int(feat_depth_k);self.feat_depth_apply_common=bool(feat_depth_apply_common)
        self.SGCN1=GCN(nfeat,nhid1,nhid2,dropout)
        if self.mf_share_encoder:self.SGCN2=FeatureGraphDepthEncoder(nfeat,nhid2,depth_k=feat_depth_k,fusion=feat_depth_fusion,dropout=dropout);self.SGCN2_list=None
        else:self.SGCN2=None;self.SGCN2_list=nn.ModuleList([FeatureGraphDepthEncoder(nfeat,nhid2,depth_k=feat_depth_k,fusion=feat_depth_fusion,dropout=dropout)for _ in range(self.num_feature_graphs)])
        self.CGCN=GCN(nfeat,nhid1,nhid2,dropout)
        self.feature_fusion=EmbeddingFeatureGraphFusion(nhid2,self.num_feature_graphs,fusion_mode=mf_fusion,dropout=dropout)
        self.common_feature_fusion=EmbeddingFeatureGraphFusion(nhid2,self.num_feature_graphs,fusion_mode=mf_fusion,dropout=dropout)
        self.common_depth_encoder=FeatureGraphDepthEncoder(nfeat,nhid2,depth_k=feat_depth_k,fusion=feat_depth_fusion,dropout=dropout)if self.feat_depth_apply_common else None
        self.view_attention=FeatureCommonFloorMultiHeadViewAttention(nhid2,num_heads=view_heads,merge=view_head_merge,view_floor_eps=view_floor_eps,view_floor_type=view_floor_type,view_floor_q_feature=view_floor_q_feature,view_floor_q_common=view_floor_q_common)
        self.MLP=nn.Sequential(nn.Linear(nhid2,nclass),nn.LogSoftmax(dim=1));self.last_depth_alpha=self.last_mf_alpha=self.last_common_mf_alpha=self.last_view_att=self.last_view_att_heads=self.last_att=None
    def _feature_embedding(self,x,fadj,index):return self.SGCN2(x,fadj)if self.mf_share_encoder else self.SGCN2_list[index](x,fadj)
    def forward(self,x,sadj,fadj_bank):
        if fadj_bank is None or len(fadj_bank)!=self.num_feature_graphs:raise ValueError("expected {} feature graphs, got {}".format(self.num_feature_graphs,0 if fadj_bank is None else len(fadj_bank)))
        emb1,com1=self.SGCN1(x,sadj),self.CGCN(x,sadj);fo,co,da=[],[],[]
        for i,fadj in enumerate(fadj_bank):
            z,a=self._feature_embedding(x,fadj,i);fo.append(z);da.append(a);co.append(self.common_depth_encoder(x,fadj)[0]if self.feat_depth_apply_common else self.CGCN(x,fadj))
        emb2,ma=self.feature_fusion(fo);com2,ca=self.common_feature_fusion(co);emb,att,heads=self.view_attention(emb1,emb2,(com1+com2)/2)
        self.last_depth_alpha=torch.stack(da,dim=1);self.last_mf_alpha,self.last_common_mf_alpha=ma,ca;self.last_view_att,self.last_view_att_heads,self.last_att=att,heads,att
        return self.MLP(emb),att,emb1,com1,com2,emb2,emb
