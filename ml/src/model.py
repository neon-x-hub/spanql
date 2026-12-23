#!/usr/bin/env python3
"""
Lightweight Tree-MLP with Sparse Parent-Child & Same-Store Message Passing (< 50k params)
+ SNGP-style Distance Prototypes, matching packages/core/src/planner/non-greedy/cost-models.ts.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sim_generator import NODE_FEAT_DIM, EDGE_FEAT_DIM


class TreeMLPCostNet(nn.Module):
    def __init__(self, node_feat_dim: int = NODE_FEAT_DIM, edge_feat_dim: int = EDGE_FEAT_DIM, hidden_dim: int = 48):
        super().__init__()
        self.H = hidden_dim

        self.node_in1 = nn.Linear(node_feat_dim, hidden_dim)
        self.node_in2 = nn.Linear(hidden_dim, hidden_dim)
        self.edge_in1 = nn.Linear(edge_feat_dim, hidden_dim)

        # Shared 2-round message passing weights (< 50k total parameters)
        self.msg_p2c = nn.Linear(3 * hidden_dim, hidden_dim)
        self.msg_c2p = nn.Linear(3 * hidden_dim, hidden_dim)
        self.msg_store = nn.Linear(2 * hidden_dim, hidden_dim)
        self.node_upd = nn.Linear(4 * hidden_dim, hidden_dim)

        self.node_head1 = nn.Linear(hidden_dim, 32)
        self.node_head2 = nn.Linear(32, 7)

        self.edge_head1 = nn.Linear(3 * hidden_dim, 32)
        self.edge_head2 = nn.Linear(32, 4)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_graph(
        self,
        node_feats: torch.Tensor,  # [V, 18]
        edge_feats: torch.Tensor,  # [E, 12]
        edge_pairs: List[Tuple[int, int]],
        same_store_pairs: List[Tuple[int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        V = node_feats.size(0)
        E = edge_feats.size(0)
        device = node_feats.device

        h_nodes = F.relu(self.node_in2(F.relu(self.node_in1(node_feats))))
        h_edges = F.relu(self.edge_in1(edge_feats)) if E > 0 else torch.zeros((0, self.H), device=device)

        if E > 0:
            p_idx = torch.tensor([p for p, _ in edge_pairs], dtype=torch.long, device=device)
            c_idx = torch.tensor([c for _, c in edge_pairs], dtype=torch.long, device=device)
        if len(same_store_pairs) > 0:
            s_i = torch.tensor([i for i, _ in same_store_pairs], dtype=torch.long, device=device)
            s_j = torch.tensor([j for _, j in same_store_pairs], dtype=torch.long, device=device)

        for _ in range(2):
            agg_p2c = torch.zeros((V, self.H), device=device)
            agg_c2p = torch.zeros((V, self.H), device=device)
            agg_store = torch.zeros((V, self.H), device=device)

            if E > 0:
                m_p2c = F.relu(self.msg_p2c(torch.cat([h_nodes[p_idx], h_nodes[c_idx], h_edges], dim=-1)))
                m_c2p = F.relu(self.msg_c2p(torch.cat([h_nodes[c_idx], h_nodes[p_idx], h_edges], dim=-1)))
                agg_p2c.index_add_(0, c_idx, m_p2c)
                agg_c2p.index_add_(0, p_idx, m_c2p)

            if len(same_store_pairs) > 0:
                m_st = F.relu(self.msg_store(torch.cat([h_nodes[s_i], h_nodes[s_j]], dim=-1)))
                agg_store.index_add_(0, s_i, m_st)
                agg_store.index_add_(0, s_j, m_st)

            h_next = F.relu(self.node_upd(torch.cat([h_nodes, agg_p2c, agg_c2p, agg_store], dim=-1)))
            h_nodes = h_nodes + h_next

        node_out = self.node_head2(F.relu(self.node_head1(h_nodes)))
        if E > 0:
            edge_cat = torch.cat([h_nodes[p_idx], h_nodes[c_idx], h_edges], dim=-1)
            edge_out = self.edge_head2(F.relu(self.edge_head1(edge_cat)))
        else:
            edge_out = torch.zeros((0, 4), device=device)

        return node_out, edge_out, h_nodes

    def export_weights_dict(self, prototypes: np.ndarray, uncertainty_threshold: float) -> Dict:
        def arr(t: torch.Tensor) -> List[float]:
            return [round(float(x), 7) for x in t.detach().cpu().numpy().reshape(-1)]

        return {
            "nodeFeatDim": NODE_FEAT_DIM,
            "edgeFeatDim": EDGE_FEAT_DIM,
            "hiddenDim": self.H,
            "paramCount": self.count_parameters(),
            "nodeIn1W": arr(self.node_in1.weight),
            "nodeIn1B": arr(self.node_in1.bias),
            "nodeIn2W": arr(self.node_in2.weight),
            "nodeIn2B": arr(self.node_in2.bias),
            "edgeIn1W": arr(self.edge_in1.weight),
            "edgeIn1B": arr(self.edge_in1.bias),
            "msgP2cW": arr(self.msg_p2c.weight),
            "msgP2cB": arr(self.msg_p2c.bias),
            "msgC2pW": arr(self.msg_c2p.weight),
            "msgC2pB": arr(self.msg_c2p.bias),
            "msgStoreW": arr(self.msg_store.weight),
            "msgStoreB": arr(self.msg_store.bias),
            "nodeUpdW": arr(self.node_upd.weight),
            "nodeUpdB": arr(self.node_upd.bias),
            "nodeHead1W": arr(self.node_head1.weight),
            "nodeHead1B": arr(self.node_head1.bias),
            "nodeHead2W": arr(self.node_head2.weight),
            "nodeHead2B": arr(self.node_head2.bias),
            "edgeHead1W": arr(self.edge_head1.weight),
            "edgeHead1B": arr(self.edge_head1.bias),
            "edgeHead2W": arr(self.edge_head2.weight),
            "edgeHead2B": arr(self.edge_head2.bias),
            "prototypes": [round(float(x), 7) for x in prototypes.reshape(-1)],
            "numPrototypes": int(prototypes.shape[0]),
            "uncertaintyThreshold": float(uncertainty_threshold),
        }



import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Optional

CF_NODE_FEAT_DIM = 30
CF_EDGE_FEAT_DIM = 20


class PerSchemaAdapter(nn.Module):
    """
    Lightweight (~325-param) frozen-trunk residual adapter matching TS SchemaAdapterWeights:
      - Bottleneck residual MLP in node hidden space: H -> bottleneck_dim -> H
      - 3-dim affine scaling/shift on context residuals [r_T, r_B, r_Unc]
      - Scalar dominance logit bias
    """

    def __init__(self, hidden_dim: int = 24, bottleneck_dim: int = 6) -> None:
        super().__init__()
        self.H = hidden_dim
        self.bottleneck_dim = bottleneck_dim
        self.node_res1 = nn.Linear(hidden_dim, bottleneck_dim)
        self.node_res2 = nn.Linear(bottleneck_dim, hidden_dim)
        nn.init.zeros_(self.node_res2.weight)
        nn.init.zeros_(self.node_res2.bias)
        self.ctx_scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        self.ctx_bias = nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.dom_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward_node(self, h_next: torch.Tensor) -> torch.Tensor:
        return h_next + self.node_res2(F.relu(self.node_res1(h_next)))

    def forward_ctx(self, raw_ctx: torch.Tensor) -> torch.Tensor:
        return raw_ctx * self.ctx_scale + self.ctx_bias


class CounterfactualCostNet(nn.Module):
    """
    Factored Cardinality/Width + Local-Context Counterfactual Residual Cost Network
    + Plan Dominance Head + Optional Per-Schema Residual Adapter.
    Matches TS `CounterfactualResidualCostModel` bit-for-bit.
    """

    def __init__(
        self,
        node_feat_dim: int = CF_NODE_FEAT_DIM,
        edge_feat_dim: int = CF_EDGE_FEAT_DIM,
        hidden_dim: int = 24,
        use_adapter: bool = False,
        adapter_bottleneck: int = 6,
    ) -> None:
        super().__init__()
        self.node_feat_dim = node_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.H = hidden_dim

        self.node_in1 = nn.Linear(node_feat_dim, hidden_dim)
        self.node_in2 = nn.Linear(hidden_dim, hidden_dim)

        # Explicit Node Cardinality & Width Predictor: H -> 16 -> 4
        # Outputs: [log_card_mult, card_logvar, log_width_mult, width_logvar]
        self.node_cw1 = nn.Linear(hidden_dim, 16)
        self.node_cw2 = nn.Linear(16, 4)

        # Edge encoder takes [edge_feats, card_p, width_p, card_c, width_c]
        self.edge_in1 = nn.Linear(edge_feat_dim + 4, hidden_dim)

        # 1-round Sparse Message Passing
        self.msg_p2c = nn.Linear(3 * hidden_dim, hidden_dim)
        self.msg_c2p = nn.Linear(3 * hidden_dim, hidden_dim)
        self.msg_store = nn.Linear(2 * hidden_dim, hidden_dim)
        self.node_upd = nn.Linear(4 * hidden_dim, hidden_dim)

        # Local-Context Counterfactual Residual Head: [3*H + 9 -> 24 -> 3]
        self.ctx_head1 = nn.Linear(3 * hidden_dim + 9, 24)
        self.ctx_head2 = nn.Linear(24, 3)

        # 3-Way Dominance Classifier Head: [10 -> 16 -> 1]
        self.dom_head1 = nn.Linear(10, 16)
        self.dom_head2 = nn.Linear(16, 1)

        self.adapter: Optional[PerSchemaAdapter] = (
            PerSchemaAdapter(hidden_dim, adapter_bottleneck) if use_adapter else None
        )

    def encode_graph(
        self,
        node_feats: torch.Tensor,
        edge_feats: torch.Tensor,
        edge_pairs: torch.Tensor,
        same_store_pairs: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        V = node_feats.size(0)
        H = self.H
        device = node_feats.device

        h0 = F.relu(self.node_in2(F.relu(self.node_in1(node_feats))))
        cw_out = self.node_cw2(F.relu(self.node_cw1(h0)))  # [V, 4]

        pred_log_card = torch.clamp(cw_out[:, 0], -2.0, 2.0)
        pred_log_width = torch.clamp(cw_out[:, 2], -1.5, 1.5)

        if edge_feats.size(0) > 0:
            p_idx = edge_pairs[:, 0]
            c_idx = edge_pairs[:, 1]
            edge_cat = torch.cat(
                [
                    edge_feats,
                    pred_log_card[p_idx].unsqueeze(-1),
                    pred_log_width[p_idx].unsqueeze(-1),
                    pred_log_card[c_idx].unsqueeze(-1),
                    pred_log_width[c_idx].unsqueeze(-1),
                ],
                dim=-1,
            )
            h_e = F.relu(self.edge_in1(edge_cat))
        else:
            h_e = torch.zeros((0, H), device=device, dtype=node_feats.dtype)

        agg_p2c = torch.zeros((V, H), device=device, dtype=node_feats.dtype)
        agg_c2p = torch.zeros((V, H), device=device, dtype=node_feats.dtype)
        agg_store = torch.zeros((V, H), device=device, dtype=node_feats.dtype)

        if edge_feats.size(0) > 0:
            p_idx = edge_pairs[:, 0]
            c_idx = edge_pairs[:, 1]
            msg_p2c = F.relu(self.msg_p2c(torch.cat([h0[p_idx], h0[c_idx], h_e], dim=-1)))
            agg_p2c.index_add_(0, c_idx, msg_p2c)

            msg_c2p = F.relu(self.msg_c2p(torch.cat([h0[c_idx], h0[p_idx], h_e], dim=-1)))
            agg_c2p.index_add_(0, p_idx, msg_c2p)

        if same_store_pairs.size(0) > 0:
            s_i = same_store_pairs[:, 0]
            s_j = same_store_pairs[:, 1]
            msg_st = F.relu(self.msg_store(torch.cat([h0[s_i], h0[s_j]], dim=-1)))
            agg_store.index_add_(0, s_i, msg_st)
            agg_store.index_add_(0, s_j, msg_st)

        h_next = F.relu(self.node_upd(torch.cat([h0, agg_p2c, agg_c2p, agg_store], dim=-1))) + h0
        if self.adapter is not None:
            h_next = self.adapter.forward_node(h_next)
        return h_next, h_e, cw_out

    def forward_context_tuples(
        self,
        h_nodes: torch.Tensor,
        h_edges: torch.Tensor,
        edge_pairs: torch.Tensor,
        edge_indices: torch.Tensor,
        parent_ctx_idx: torch.Tensor,
        cand_mode_idx: torch.Tensor,
    ) -> torch.Tensor:
        p_idx = edge_pairs[edge_indices, 0]
        c_idx = edge_pairs[edge_indices, 1]
        p_oh = F.one_hot(parent_ctx_idx.long(), num_classes=5).float()
        c_oh = F.one_hot(cand_mode_idx.long(), num_classes=4).float()
        ctx_in = torch.cat([h_nodes[p_idx], h_nodes[c_idx], h_edges[edge_indices], p_oh, c_oh], dim=-1)
        out = self.ctx_head2(F.relu(self.ctx_head1(ctx_in)))  # [N, 3]: raw rT, rB, rUnc
        if self.adapter is not None:
            out = self.adapter.forward_ctx(out)
        return out

    def forward_dominance(self, dom_feats: torch.Tensor) -> torch.Tensor:
        out = self.dom_head2(F.relu(self.dom_head1(dom_feats))).squeeze(-1)
        if self.adapter is not None:
            out = out + self.adapter.dom_bias.squeeze(0)
        return out


def export_counterfactual_weights(
    net: CounterfactualCostNet,
    prototypes: np.ndarray,
    uncertainty_threshold: float,
) -> Dict[str, Any]:
    def flat(t: torch.Tensor) -> List[float]:
        return [round(float(x), 7) for x in t.detach().cpu().numpy().reshape(-1)]

    param_count = sum(p.numel() for p in net.parameters())
    out: Dict[str, Any] = {
        "nodeFeatDim": int(net.node_feat_dim),
        "edgeFeatDim": int(net.edge_feat_dim),
        "hiddenDim": int(net.H),
        "paramCount": int(param_count),
        "nodeIn1W": flat(net.node_in1.weight),
        "nodeIn1B": flat(net.node_in1.bias),
        "nodeIn2W": flat(net.node_in2.weight),
        "nodeIn2B": flat(net.node_in2.bias),
        "nodeCW1W": flat(net.node_cw1.weight),
        "nodeCW1B": flat(net.node_cw1.bias),
        "nodeCW2W": flat(net.node_cw2.weight),
        "nodeCW2B": flat(net.node_cw2.bias),
        "msgP2cW": flat(net.msg_p2c.weight),
        "msgP2cB": flat(net.msg_p2c.bias),
        "msgC2pW": flat(net.msg_c2p.weight),
        "msgC2pB": flat(net.msg_c2p.bias),
        "msgStoreW": flat(net.msg_store.weight),
        "msgStoreB": flat(net.msg_store.bias),
        "nodeUpdW": flat(net.node_upd.weight),
        "nodeUpdB": flat(net.node_upd.bias),
        "edgeIn1W": flat(net.edge_in1.weight),
        "edgeIn1B": flat(net.edge_in1.bias),
        "ctxHead1W": flat(net.ctx_head1.weight),
        "ctxHead1B": flat(net.ctx_head1.bias),
        "ctxHead2W": flat(net.ctx_head2.weight),
        "ctxHead2B": flat(net.ctx_head2.bias),
        "domHead1W": flat(net.dom_head1.weight),
        "domHead1B": flat(net.dom_head1.bias),
        "domHead2W": flat(net.dom_head2.weight),
        "domHead2B": flat(net.dom_head2.bias),
        "prototypes": [round(float(x), 7) for x in prototypes.reshape(-1)],
        "numPrototypes": int(len(prototypes)),
        "uncertaintyThreshold": float(uncertainty_threshold),
    }
    if net.adapter is not None:
        out["adapter"] = {
            "bottleneckDim": int(net.adapter.bottleneck_dim),
            "nodeRes1W": flat(net.adapter.node_res1.weight),
            "nodeRes1B": flat(net.adapter.node_res1.bias),
            "nodeRes2W": flat(net.adapter.node_res2.weight),
            "nodeRes2B": flat(net.adapter.node_res2.bias),
            "ctxScale": flat(net.adapter.ctx_scale),
            "ctxBias": flat(net.adapter.ctx_bias),
            "domBias": round(float(net.adapter.dom_bias.item()), 7),
        }
    return out
