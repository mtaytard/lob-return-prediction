from models.tlob import TLOB


def pick_model(
    model_type,
    hidden_dim,
    num_layers,
    seq_size,
    num_features,
    num_heads=1,
    is_sin_emb=True,
    num_outputs=3,
    use_dual_attention=False,
):
    # Only TLOB is supported in this stripped-down BTC-only fork.
    if model_type != "TLOB":
        raise ValueError(
            f"Unsupported model_type={model_type!r}. Only 'TLOB' is available "
            f"in this fork."
        )
    return TLOB(
        hidden_dim,
        num_layers,
        seq_size,
        num_features,
        num_heads,
        is_sin_emb,
        num_outputs=num_outputs,
        use_dual_attention=use_dual_attention,
    )
