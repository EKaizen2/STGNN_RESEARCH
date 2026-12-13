"""MaGNet backbone: original architecture stack without the regression head."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn

from stgnn.models.magnet.f2d_attn import SelfAttention2D_F
from stgnn.models.magnet.hypergraph import GenerateGlobalHypergraph, GenerateLocalHypergraph
from stgnn.models.magnet.mage import MambaMoEGRUAttentionBlock
from stgnn.models.magnet.s2d_attn import SelfAttention2D_N
from stgnn.models.spatial_mode import validate_spatial_mode


class MaGNetBackbone(nn.Module):
    """
    Paper-faithful MaGNet stack for one graph snapshot [N, T, F].

    Batch dimension is handled by the trend wrapper; each sample runs the same
    block order as the reference implementation:
      embedding -> MAGE -> F2DAttn -> local hypergraph -> N2DAttn -> global hypergraph
    """

    def __init__(
        self,
        N: int,
        T: int,
        F: int,
        dim: int,
        num_MAGE: int,
        num_experts: int,
        num_heads_mha: int,
        num_F2DAttn: int,
        num_channels: int,
        num_heads_CausalMHA: int,
        num_TCH: int,
        TopK: int,
        M1: int,
        num_S2DAttn: int,
        num_GPH: int,
        M2: int,
        dropout: float = 0.1,
        spatial_mode: str = "full",
    ):
        super().__init__()
        self.N = int(N)
        self.T = int(T)
        self.F_in = int(F)
        self.dim = int(dim)
        self.spatial_mode = validate_spatial_mode(spatial_mode)

        self.embedding = nn.Sequential(
            nn.Linear(F, F),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(F, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.mambamoegrumha = MambaMoEGRUAttentionBlock(
            T=T,
            dim=dim,
            depth=num_MAGE,
            d_state=16,
            dropout=dropout,
            m_expand=4,
            num_experts=num_experts,
            gru_layer=1,
            gru_bidirectional=False,
            num_heads_mha=num_heads_mha,
        )

        self.self_attention_f = SelfAttention2D_F(
            N=N,
            T=T,
            F=dim,
            N_dim=num_channels,
            D=T,
            num_SelfAttention2D_Block_F=num_F2DAttn,
            dropout=dropout,
        )

        self.self_attention_n = SelfAttention2D_N(
            N=N,
            T=T,
            F=dim,
            T_dim=num_channels,
            D=dim,
            num_SelfAttention2D_Block_N=num_S2DAttn,
            dropout=dropout,
        )

        self.local_hypergraph = GenerateLocalHypergraph(
            N=N,
            T=T,
            F=dim,
            num_heads_CausalMHA=num_heads_CausalMHA,
            Kn=TopK,
            num_Local_HGConv=num_TCH,
            num_local_hyperedge=M1,
            dropout=dropout,
        )

        self.global_hypergraph = GenerateGlobalHypergraph(
            T=T,
            F=dim,
            num_global_hyperedge=M2,
            num_Global_HGConv=num_GPH,
            dropout=dropout,
        )

    @property
    def flat_dim(self) -> int:
        return self.T * self.dim

    def forward(
        self,
        x: torch.Tensor,
        return_spatial_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: [N, T, F_in]
        Returns:
            flat representation [N, T*dim], optional spatial attention [N, N]
        """
        if x.shape != (self.N, self.T, self.F_in):
            raise ValueError(
                f"MaGNetBackbone expected [N={self.N}, T={self.T}, F={self.F_in}], got {tuple(x.shape)}"
            )

        x = self.embedding(x)
        if self.spatial_mode == "temporal_only":
            # MaGNet's MoE gate normalizes assignments over its leading axis.
            # Passing all nodes together would therefore retain cross-node
            # coupling even after the explicit graph modules are bypassed.
            # Apply the shared temporal block one node at a time instead.
            x = torch.cat(
                [self.mambamoegrumha(x[node:node + 1]) for node in range(self.N)],
                dim=0,
            )
        else:
            x = self.mambamoegrumha(x)
        if self.spatial_mode == "temporal_only":
            return x.reshape(self.N, self.flat_dim), None
        x, _ = self.self_attention_f(x)
        x, _, _ = self.local_hypergraph(x)
        g, att_n = self.self_attention_n(x)
        x, _, _ = self.global_hypergraph(x, g)

        spatial_attn = None
        if return_spatial_attn and att_n:
            spatial_attn = att_n[-1]
        return x, spatial_attn
