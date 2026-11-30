import os
import re
from enum import Enum

import torch


class DatasetType(Enum):
    BTC = "BTC"


class ModelType(Enum):
    TLOB = "TLOB"


class SamplingType(Enum):
    TIME = "time"
    NONE = "none"


# Prediction horizons (in number of LOB events) for which BTCDataBuilder
# precomputes labels. experiment.horizon / experiment.horizons must select
# from this list; changing it requires re-running preprocessing.
HORIZONS = [2, 5, 10, 20, 50, 100, 200]


def format_horizons(horizons):
    """Stable string tag for a horizon set, e.g. [5, 10, 20] -> "5-10-20".

    Used to name walk-forward run/forecast directories so the writer
    (run_walkforward.py) and reader (run_walkforward_eval.py) agree.
    """
    return "-".join(str(int(h)) for h in horizons)


def attention_tag(use_dual_attention):
    """Run-directory suffix for the attention variant.

    Empty for dual attention so every pre-ablation run keeps its existing
    paths; "_temporal" for the temporal-only ablation so its checkpoints,
    forecasts and eval outputs land beside — never on top of — the dual ones.
    """
    return "" if use_dual_attention else "_temporal"


def feature_tag(include_ofi):
    """Run-directory suffix for the input feature set.

    Empty when OFI is kept (legacy 50-column runs). "_lob40" when only
    the classical 40 LOB columns are used, so those jobs cannot overwrite
    the OFI artefacts.
    """
    return "" if include_ofi else "_lob40"


def wf_run_tag(use_dual_attention, include_ofi):
    """Combined walk-forward / eval directory suffix.

    Legacy naming, kept so runs made before experiment.name existed stay
    reachable. New runs should set experiment.name (see run_leaf).
    """
    return attention_tag(use_dual_attention) + feature_tag(include_ofi)


# Characters allowed in experiment.name. Names become directory components,
# so anything that could escape the run root or confuse a glob is rejected.
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_run_name(name):
    """Return a clean experiment.name or raise with a usable message.

    The name identifies a thesis test (e.g. "B0", "B3_dual_attention") and
    becomes the top-level run directory, so every artifact of that test —
    forecasts, pretrain weights, per-fold checkpoints, eval outputs —
    lives under one browsable folder.
    """
    name = str(name).strip()
    if not name:
        raise ValueError(
            "experiment.name is empty. Name the test being run, e.g. "
            "experiment.name=B0. It becomes the run directory under "
            "$TLOB_CKPT_DIR/TLOB/."
        )
    if not _NAME_RE.match(name):
        raise ValueError(
            f"experiment.name={name!r} is not a valid directory name. Use "
            f"letters, digits, '.', '_' or '-', starting with a letter or "
            f"digit (e.g. B0, B2_multi_horizon)."
        )
    return name


def run_leaf(name, seed):
    """Run directory for one (test, seed), relative to $TLOB_CKPT_DIR/TLOB.

        B0/seed1/            <- run root
          run_config.json    <- resolved config + identity of this test
          pretrain_state.pt
          forecasts/fold_0000.parquet ...
          eval/h10/metrics.json ...

    Seeds are separate leaves so concurrent seed jobs never share state,
    and one test's artifacts are never mixed with another's.
    """
    return f"{validate_run_name(name)}/seed{int(seed)}"


PRECISION = 32
N_LOB_LEVELS = 10
N_BOOK_COLS = 4 * N_LOB_LEVELS  # 40: 10 levels × (bid px, bid sz, ask px, ask sz)
LEN_LEVEL = 4
LEN_ORDER = 6
# Default future-smoothing window for walk-forward targets. Overridable
# at run time via experiment.len_smooth (1 = raw point-to-point return).
# Preprocessing still writes pct_change.npy with this default; the
# walk-forward trainer recomputes targets from the book so a sweep of
# len_smooth does not require re-preprocessing.
LEN_SMOOTH = 5

# Return scale: r_bp = BP_SCALE * (fut_smoothed_mid - mid_t) / mid_t
BP_SCALE = 10_000.0

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

DATA_DIR = os.environ.get("TLOB_DATA_DIR", "data")
DIR_SAVED_MODEL = os.environ.get("TLOB_CKPT_DIR", os.path.join(DATA_DIR, "checkpoints"))
DIR_EXPERIMENTS = os.environ.get("TLOB_EXPERIMENTS_DIR", os.path.join(DATA_DIR, "experiments"))
RECON_DIR = os.environ.get("TLOB_RECON_DIR", os.path.join(DATA_DIR, "reconstructions"))

PROJECT_NAME = "Project-name"
SPLIT_RATES = [0.8, 0.1, 0.1]
WANDB_API = "your API"
WANDB_USERNAME = "Your username"
