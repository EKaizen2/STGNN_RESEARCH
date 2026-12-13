"""Forward-contract and cross-node invariance checks for STGNN ablations."""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stgnn.models.astgcn_trend import ASTGCNTrendPredictor
from stgnn.models.dygraphformer_trend import DyGraphformerTrendPredictor
from stgnn.models.gwn_trend import GWNTrendPredictor
from stgnn.models.magnet_trend import MaGNetTrendPredictor
from stgnn.models.stgat_trend import STGATTrendPredictor
from stgnn.models.tcgpn_trend import TCGPNTrendPredictor


NODES = 3
WINDOW = 4
FEATURES = 2
HORIZON = 2


def _builders(spatial_mode):
    common = {
        "input_dim": FEATURES,
        "output_dim": 2,
        "num_nodes": NODES,
        "horizon": HORIZON,
        "slope_mode": "signed",
        "spatial_mode": spatial_mode,
        "device": "cpu",
        "dropout": 0.0,
    }
    return {
        "gwn": lambda: GWNTrendPredictor(
            residual_channels=4,
            dilation_channels=4,
            skip_channels=4,
            end_channels=4,
            kernel_size=2,
            blocks=1,
            layers=1,
            **common
        ),
        "astgcn": lambda: ASTGCNTrendPredictor(
            K=2,
            num_of_chev_filters=4,
            num_of_time_filters=4,
            end_channels=4,
            time_conv_strides=1,
            **common
        ),
        "tcgpn": lambda: TCGPNTrendPredictor(
            time_step=WINDOW,
            input_embedding_temporal_hidden_dim=4,
            input_embedding_temporal_out_dim=4,
            gat_output_dim=4,
            num_head=1,
            transformer_encoder_hidden_dim=4,
            transformer_encoder_output_dim=4,
            transformer_encoder_head_num=1,
            transformer_decoder_hidden_dim=4,
            transformer_decoder_output_dim=4,
            transformer_decoder_head_num=1,
            gen_graph_hidden_dim=4,
            output_hidden_dim=4,
            **common
        ),
        "stgat": lambda: STGATTrendPredictor(
            window_size=WINDOW,
            hidden_channels=4,
            out_channels=4,
            heads=1,
            num_layers=1,
            kernel_size=3,
            graph_top_k=2,
            **common
        ),
        "dygraphformer": lambda: DyGraphformerTrendPredictor(
            input_len=WINDOW,
            embed_dim=4,
            num_layers=1,
            num_heads=1,
            seg_len=2,
            num_subgraphs=1,
            **common
        ),
        "magnet": lambda: MaGNetTrendPredictor(
            window_size=WINDOW,
            dim=4,
            num_MAGE=1,
            num_experts=2,
            num_heads_mha=1,
            num_F2DAttn=1,
            num_channels=2,
            num_heads_CausalMHA=1,
            num_TCH=1,
            TopK=4,
            M1=4,
            num_S2DAttn=1,
            num_GPH=1,
            M2=2,
            **common
        ),
    }


def test_full_and_temporal_only_forward_contracts():
    x = torch.randn(2, NODES, WINDOW, FEATURES)
    for spatial_mode in ("full", "temporal_only"):
        for name, build in _builders(spatial_mode).items():
            model = build().eval()
            with torch.no_grad():
                output = model(x)
            assert output.shape == (2, NODES, HORIZON, 2), (
                name,
                spatial_mode,
                output.shape,
            )


def test_temporal_only_predictions_are_invariant_to_other_nodes():
    x = torch.randn(2, NODES, WINDOW, FEATURES)
    perturbed = x.clone()
    perturbed[:, 1:, :, :] = torch.randn_like(perturbed[:, 1:, :, :]) * 20.0

    for name, build in _builders("temporal_only").items():
        model = build().eval()
        with torch.no_grad():
            baseline = model(x)[:, 0]
            changed = model(perturbed)[:, 0]
        assert torch.allclose(baseline, changed, atol=1e-5, rtol=1e-5), name
        assert model.get_learned_adjacency() is None, name


def test_full_and_temporal_only_complete_a_training_step():
    x = torch.randn(2, NODES, WINDOW, FEATURES)
    target = torch.randn(2, NODES, HORIZON, 2)
    for spatial_mode in ("full", "temporal_only"):
        for name, build in _builders(spatial_mode).items():
            model = build()
            # Match production's pre-optimizer lazy-module warmup.
            model.eval()
            with torch.no_grad():
                model(x[:1])
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            model.train()
            optimizer.zero_grad()
            output = model(x)
            loss = torch.mean((output - target) ** 2)
            assert torch.isfinite(loss), (name, spatial_mode)
            loss.backward()
            assert any(
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ), (name, spatial_mode)
            optimizer.step()


if __name__ == "__main__":
    test_full_and_temporal_only_forward_contracts()
    test_temporal_only_predictions_are_invariant_to_other_nodes()
    test_full_and_temporal_only_complete_a_training_step()
    print("All STGNN spatial-mode tests passed.")
