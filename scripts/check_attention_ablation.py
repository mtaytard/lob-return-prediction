"""Sanity-check the temporal-only ablation against dual attention.

Asserts that both variants accept the same input, return the same output
shape, and that the dual path is unchanged (same module list, same
parameter count) so previous dual-attention runs stay comparable.

    python scripts/check_attention_ablation.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import constants as cst
from models.tlob import TLOB

SEQ_SIZE = 128
HIDDEN_DIM = 40
NUM_LAYERS = 4
NUM_HEADS = 1
NUM_FEATURES = 40
NUM_OUTPUTS = 3
BATCH = 8


def build(use_dual_attention):
    torch.manual_seed(0)
    model = TLOB(
        HIDDEN_DIM,
        NUM_LAYERS,
        SEQ_SIZE,
        NUM_FEATURES,
        NUM_HEADS,
        True,
        num_outputs=NUM_OUTPUTS,
        use_dual_attention=use_dual_attention,
    ).to(cst.DEVICE)
    return model


def main():
    x = torch.randn(BATCH, SEQ_SIZE, NUM_FEATURES, device=cst.DEVICE)

    dual = build(True)
    temporal = build(False)

    with torch.no_grad():
        out_dual = dual(x)
        out_temporal = temporal(x)

    n_dual = sum(p.numel() for p in dual.parameters() if p.requires_grad)
    n_temporal = sum(p.numel() for p in temporal.parameters() if p.requires_grad)

    print(f"device: {cst.DEVICE}")
    print(f"dual         attention blocks={len(dual.layers)}  params={n_dual:,}  out={tuple(out_dual.shape)}")
    print(f"temporal-only attention blocks={len(temporal.layers)}  params={n_temporal:,}  out={tuple(out_temporal.shape)}")
    print(f"param ratio temporal/dual: {n_temporal / n_dual:.3f}")

    assert out_dual.shape == (BATCH, NUM_OUTPUTS), out_dual.shape
    assert out_temporal.shape == (BATCH, NUM_OUTPUTS), out_temporal.shape
    assert len(dual.layers) == 2 * NUM_LAYERS
    assert len(temporal.layers) == NUM_LAYERS
    assert dual.seq_proj is None and temporal.seq_proj is not None
    assert torch.isfinite(out_dual).all() and torch.isfinite(out_temporal).all()

    # The head must see the same flattened width in both variants.
    head_in = dual.final_layers[0].in_features
    assert head_in == temporal.final_layers[0].in_features == (HIDDEN_DIM // 4) * (SEQ_SIZE // 4)
    print(f"shared head input width: {head_in}")

    # Backward pass reaches every parameter (catches a dangling seq_proj).
    for name, model in (("dual", dual), ("temporal", temporal)):
        model.zero_grad()
        model(x).sum().backward()
        missing = [
            n for n, p in model.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        assert not missing, f"{name}: no grad for {missing}"
    print("backward: all parameters receive gradients in both variants")

    # Widths that bring the temporal-only model near dual's parameter count,
    # for the optional capacity-matched arm of the ablation.
    print("\ntemporal-only params by hidden_dim (dual reference "
          f"{n_dual:,} at hidden_dim={HIDDEN_DIM}):")
    for hidden_dim in (40, 64, 96, 128, 160, 192):
        torch.manual_seed(0)
        m = TLOB(
            hidden_dim, NUM_LAYERS, SEQ_SIZE, NUM_FEATURES, NUM_HEADS,
            True, num_outputs=NUM_OUTPUTS, use_dual_attention=False,
        )
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"  hidden_dim={hidden_dim:4d}  params={n:>12,}  ratio_to_dual={n / n_dual:.2f}")

    print("\nOK")


if __name__ == "__main__":
    main()
