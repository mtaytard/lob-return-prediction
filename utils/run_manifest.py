"""Run identity and layout: where a test's artifacts live, and what it is.

Both the trainer (``run_walkforward``) and the evaluator
(``run_walkforward_eval``) resolve their directories through
``resolve_run_dir`` here, so the writer and reader cannot drift apart.

Every run directory carries a ``run_config.json`` describing the test that
produced it. That file exists so downstream tooling reads facts instead of
parsing directory names, and so re-using an ``experiment.name`` with
different settings fails loudly instead of silently mixing two tests'
forecasts in one folder.

The manifest has two parts:

``identity``
    The knobs that define the experiment. Two runs with equal identity are
    the same test and may share a directory (e.g. a SLURM job resuming a
    later fold range). Any difference means a different test.

``config``
    The fully-resolved Hydra config, for provenance. Never compared —
    it contains volatile fields (paths, W&B flags, resume slices).
"""

import json
import os
import time
from typing import Optional

import omegaconf

import constants as cst

MANIFEST_NAME = "run_config.json"


def resolve_run_dir(config, *, dataset_name, seq_size, horizons, seed) -> str:
    """Absolute run directory for this test — the single source of truth.

    With ``experiment.name`` set:  ``$TLOB_CKPT_DIR/TLOB/<name>/seed<S>/``
    One browsable folder per thesis test, holding its forecasts, pretrain
    weights, per-fold checkpoints and eval outputs.

    Without it, the legacy derived name (dataset / seq_size / horizons /
    seed / attention / features) is used so runs made before
    ``experiment.name`` existed stay reachable at their original paths.

    The trainer writes here and the evaluator reads from here, so both call
    this rather than rebuilding the path independently.
    """
    name = str(getattr(config.experiment, "name", "") or "").strip()
    if name:
        return os.path.join(cst.DIR_SAVED_MODEL, "TLOB", cst.run_leaf(name, seed))

    legacy = (
        f"{dataset_name}_seq_size_{seq_size}"
        f"_horizon_{cst.format_horizons(horizons)}_seed_{seed}_wf_reg"
        + cst.wf_run_tag(
            bool(config.model.hyperparameters_fixed.get("use_dual_attention", False)),
            bool(getattr(config.experiment, "include_ofi", False)),
        )
    )
    return os.path.join(cst.DIR_SAVED_MODEL, "TLOB", legacy)

# Knobs that define a test. Deliberately excludes fold_start / fold_end
# (SLURM resume slices of the same run), is_wandb, and every *_dir field.
_IDENTITY_EXPERIMENT_KEYS = (
    "mode",
    "seed",
    "include_ofi",
    "len_smooth",
    "fold_mode",
    "train_minutes",
    "val_minutes",
    "test_minutes",
    "step_minutes",
    "walkforward_max_epochs",
    "pretrain_minutes",
    "pretrain_val_minutes",
    "pretrain_max_epochs",
    "pretrain_early_stop_patience",
    "optimizer",
    "weight_decay",
    "regression_loss",
    "huber_delta",
    "huber_weight_alpha",
    "corr_loss_lambda",
    "lr_scheduler",
    "lr_warmup_pct",
    "lr_min_frac",
    "baseline_type",
)

_IDENTITY_MODEL_KEYS = (
    "num_layers",
    "hidden_dim",
    "num_heads",
    "is_sin_emb",
    "use_dual_attention",
    "lr",
    "seq_size",
)

_IDENTITY_DATASET_KEYS = (
    "dates",
    "source",
    "sampling_type",
    "sampling_time",
    "batch_size",
)


def _plain(value):
    """Convert OmegaConf containers / enums to comparable JSON primitives."""
    if isinstance(value, (omegaconf.ListConfig, omegaconf.DictConfig)):
        value = omegaconf.OmegaConf.to_container(value, resolve=True)
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if hasattr(value, "value") and hasattr(value, "name"):  # Enum
        return str(value.value)
    return value


def run_identity(config, horizons) -> dict:
    """The knobs that define this test, as JSON-comparable primitives."""
    hp = config.model.hyperparameters_fixed
    return {
        "horizons": [int(h) for h in horizons],
        "model": {k: _plain(hp.get(k)) for k in _IDENTITY_MODEL_KEYS},
        "dataset": {
            k: _plain(getattr(config.dataset, k, None))
            for k in _IDENTITY_DATASET_KEYS
        },
        "experiment": {
            k: _plain(getattr(config.experiment, k, None))
            for k in _IDENTITY_EXPERIMENT_KEYS
        },
    }


def _diff(old: dict, new: dict, prefix: str = "") -> list[str]:
    """Human-readable list of identity differences, deepest key first."""
    out: list[str] = []
    for key in sorted(set(old) | set(new)):
        path = f"{prefix}{key}"
        a, b = old.get(key, "<absent>"), new.get(key, "<absent>")
        if isinstance(a, dict) and isinstance(b, dict):
            out.extend(_diff(a, b, prefix=f"{path}."))
        elif a != b:
            out.append(f"  {path}: recorded={a!r}  requested={b!r}")
    return out


def write_run_manifest(
    run_dir: str,
    config,
    horizons,
    *,
    allow_overwrite: bool = False,
    extra: Optional[dict] = None,
) -> dict:
    """Write (or verify) ``run_config.json`` in ``run_dir``.

    On first write the manifest is created. On later writes the recorded
    identity must match, otherwise this raises — that is the guard against
    pointing two different tests at the same ``experiment.name``. Pass
    ``allow_overwrite=True`` (experiment.allow_run_overwrite) to replace a
    mismatched manifest deliberately.
    """
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, MANIFEST_NAME)
    identity = run_identity(config, horizons)

    if os.path.exists(path):
        try:
            with open(path) as fh:
                recorded = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"  WARNING: unreadable {path} ({exc!r}); rewriting.")
            recorded = None

        if recorded is not None:
            differences = _diff(recorded.get("identity", {}), identity)
            if not differences:
                print(f"  Run manifest matches: {path}")
                return identity
            if not allow_overwrite:
                raise ValueError(
                    f"{run_dir} already holds a different experiment.\n"
                    + "\n".join(differences)
                    + "\n\nUse a new experiment.name for this variant, or pass "
                    "experiment.allow_run_overwrite=true to overwrite the "
                    "existing run."
                )
            print(
                f"  WARNING: overwriting manifest with a different identity "
                f"({len(differences)} field(s) differ) because "
                f"allow_run_overwrite=true."
            )

    try:
        full_config = omegaconf.OmegaConf.to_container(config, resolve=True)
    except Exception:
        full_config = {}

    payload = {
        "identity": identity,
        "config": full_config,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
    }
    if extra:
        payload.update(extra)

    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"  Wrote run manifest: {path}")
    return identity


def read_run_manifest(run_dir: str) -> Optional[dict]:
    """Load a run's manifest, or None when absent/unreadable.

    Used by cross-run tooling so comparisons key off recorded settings
    rather than directory names.
    """
    path = os.path.join(run_dir, MANIFEST_NAME)
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None
