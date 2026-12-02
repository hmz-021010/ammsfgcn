import torch

from models_clean_depth import CleanEMFGFeatureDepthAMGCN


class CleanEMFGFeatureDepthTopologyResidualAMGCN(CleanEMFGFeatureDepthAMGCN):
    def __init__(self, *args, topology_residual=False,
                 topology_residual_lambda=0.0,
                 topology_residual_mode="convex", **kwargs):
        super(CleanEMFGFeatureDepthTopologyResidualAMGCN, self).__init__(*args, **kwargs)
        if topology_residual_mode != "convex":
            raise ValueError("topology_residual_mode must be convex")
        if topology_residual_lambda < 0.0 or topology_residual_lambda > 1.0:
            raise ValueError("topology_residual_lambda must be in [0, 1]")
        self.topology_residual = bool(topology_residual)
        self.topology_residual_lambda = float(topology_residual_lambda)
        self.topology_residual_mode = topology_residual_mode

        self.last_topology_residual_lambda = self.topology_residual_lambda
        self.last_topology_residual_mode = self.topology_residual_mode
        self.last_topology_residual_enabled = self.topology_residual
        self.last_topology_residual_final_norm_mean = 0.0
        self.last_topology_residual_topology_norm_mean = 0.0
        self.last_topology_residual_output_norm_mean = 0.0
        self.last_topology_residual_delta_norm_mean = 0.0

    def _reset_topology_residual_diagnostics(self):
        self.last_topology_residual_lambda = self.topology_residual_lambda
        self.last_topology_residual_mode = self.topology_residual_mode
        self.last_topology_residual_enabled = self.topology_residual
        self.last_topology_residual_final_norm_mean = 0.0
        self.last_topology_residual_topology_norm_mean = 0.0
        self.last_topology_residual_output_norm_mean = 0.0
        self.last_topology_residual_delta_norm_mean = 0.0

    def forward(self, x, sadj, fadj_bank):
        output, att, emb1, com1, com2, emb2, emb = super(
            CleanEMFGFeatureDepthTopologyResidualAMGCN, self
        ).forward(x, sadj, fadj_bank)
        self._reset_topology_residual_diagnostics()
        if not self.topology_residual:
            return output, att, emb1, com1, com2, emb2, emb
        if self.topology_residual_mode != "convex":
            raise ValueError("topology_residual_mode must be convex")
        if emb1.size() != emb.size():
            raise ValueError(
                "topology residual requires matching dimensions, got topology {} and final {}".format(
                    tuple(emb1.size()), tuple(emb.size())
                )
            )

        lam = self.topology_residual_lambda
        emb_res = (1.0 - lam) * emb + lam * emb1
        output_res = self.MLP(emb_res)
        with torch.no_grad():
            self.last_topology_residual_final_norm_mean = torch.norm(emb, p=2, dim=1).mean().item()
            self.last_topology_residual_topology_norm_mean = torch.norm(emb1, p=2, dim=1).mean().item()
            self.last_topology_residual_output_norm_mean = torch.norm(emb_res, p=2, dim=1).mean().item()
            self.last_topology_residual_delta_norm_mean = torch.norm(emb_res - emb, p=2, dim=1).mean().item()
        return output_res, att, emb1, com1, com2, emb2, emb_res
