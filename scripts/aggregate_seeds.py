#!/usr/bin/env python3
"""Aggregate walk-forward eval metrics across seeds of one (or two) tests.

Discovers ``<root>/<name>/seed*/eval/h*/metrics.json`` (the layout written
when ``experiment.name`` is set) and, as a fallback, the older
``eval_h{H}_reg*_seed{S}/metrics.json`` leaves.

    python scripts/aggregate_seeds.py --name B0
    python scripts/aggregate_seeds.py --dir /scratch/$USER/tlob_checkpoints/TLOB/B0
    python scripts/aggregate_seeds.py --name B0 --name B3_dual --compare

Writes ``<experiment_dir>/aggregate.json`` and ``aggregate.md``. With
``--compare``, also writes a paired fold-level test of the two named
experiments (mean over seeds per fold, then paired t / Wilcoxon).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional


SEED_DIR_RE = re.compile(r"^seed(\d+)$")
NEW_HORIZON_RE = re.compile(r"^h(\d+)$")
LEGACY_EVAL_RE = re.compile(r"^eval_h(\d+)_reg.*_seed(\d+)$")

# (section_path, field) — section_path is dotted from the metrics.json root.
HEADLINE = (
    ("pooled.model.regression", "target_pearson_ic"),
    ("pooled.model.regression", "realized_pearson_ic"),
    ("pooled.model.regression", "target_rank_ic"),
    ("pooled.model.regression", "directional_accuracy"),
    ("pooled.model.regression", "mae_bp"),
    ("pooled.model.regression", "rmse_bp"),
    ("benchmark.model.vs_training_labels", "corr"),
    ("benchmark.model.vs_training_labels", "scaling"),
    ("benchmark.model.vs_training_labels", "realization_bps"),
    ("benchmark.model.vs_training_labels", "abs_yhat_bps"),
    ("benchmark.model.vs_point_returns", "corr"),
    ("benchmark.model.vs_point_returns", "scaling"),
    ("benchmark.model.vs_point_returns", "realization_bps"),
    ("benchmark.model.vs_point_returns", "abs_yhat_bps"),
)

FOLD_METRIC = "target_pearson_ic"


def _get(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _finite(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def mean_std(values: list[float]) -> dict:
    """Sample mean and sd (ddof=1). One value → sd is null, not 0."""
    clean = [v for v in values if v is not None]
    if not clean:
        return {"mean": None, "std": None, "n": 0, "values": []}
    if len(clean) == 1:
        return {"mean": clean[0], "std": None, "n": 1, "values": clean}
    return {
        "mean": statistics.mean(clean),
        "std": statistics.stdev(clean),
        "n": len(clean),
        "values": clean,
    }


def _two_tailed_p_from_t(t_stat: float, df: int) -> Optional[float]:
    """Two-sided p-value. Prefers scipy; falls back to a normal tail (fine at n≳30)."""
    if df < 1 or math.isnan(t_stat):
        return None
    try:
        from scipy import stats as scipy_stats

        return float(2 * scipy_stats.t.sf(abs(t_stat), df))
    except Exception:
        if df < 30:
            return None
        return float(math.erfc(abs(t_stat) / math.sqrt(2.0)))


def _paired_tests(a: list[float], b: list[float]) -> dict:
    """Paired tests of a vs b (same length, same fold order)."""
    if len(a) != len(b) or len(a) < 2:
        return {"n_folds": len(a), "mean_diff": None, "t_stat": None, "p_value": None}
    diffs = [x - y for x, y in zip(a, b)]
    mean_diff = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    se = sd / math.sqrt(len(diffs)) if sd > 0 else float("nan")
    t_stat = mean_diff / se if se and se == se and se > 0 else float("nan")
    out = {
        "n_folds": len(diffs),
        "mean_diff": mean_diff,
        "t_stat": None if math.isnan(t_stat) else t_stat,
        "p_value": _two_tailed_p_from_t(t_stat, len(diffs) - 1),
        "wilcoxon_p": None,
    }
    try:
        from scipy import stats as scipy_stats

        t_res = scipy_stats.ttest_rel(a, b, nan_policy="omit")
        out["t_stat"] = float(t_res.statistic)
        out["p_value"] = float(t_res.pvalue)
        if len(diffs) >= 10:
            w_res = scipy_stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
            out["wilcoxon_p"] = float(w_res.pvalue)
    except Exception:
        pass
    return out


def default_root() -> Path:
    ckpt = os.environ.get("TLOB_CKPT_DIR", "").strip()
    if ckpt:
        return Path(ckpt) / "TLOB"
    return Path("data") / "checkpoints" / "TLOB"


def discover_metrics(experiment_dir: Path) -> dict[int, dict[int, Path]]:
    """seed -> {horizon -> metrics.json} for one experiment directory."""
    found: dict[int, dict[int, Path]] = defaultdict(dict)

    for seed_dir in experiment_dir.iterdir() if experiment_dir.is_dir() else []:
        if not seed_dir.is_dir():
            continue
        m_seed = SEED_DIR_RE.match(seed_dir.name)
        if not m_seed:
            continue
        seed = int(m_seed.group(1))
        eval_root = seed_dir / "eval"
        if eval_root.is_dir():
            for h_dir in eval_root.iterdir():
                m_h = NEW_HORIZON_RE.match(h_dir.name)
                metrics = h_dir / "metrics.json"
                if m_h and metrics.is_file():
                    found[seed][int(m_h.group(1))] = metrics

    # Legacy leaves living directly under the experiment dir
    # (Tests/Dual vs Temporal attention/dual_lob40/eval_h10_reg_lob40_seed1).
    for child in experiment_dir.iterdir() if experiment_dir.is_dir() else []:
        if not child.is_dir():
            continue
        m = LEGACY_EVAL_RE.match(child.name)
        metrics = child / "metrics.json"
        if m and metrics.is_file():
            found[int(m.group(2))][int(m.group(1))] = metrics

    if not found:
        raise FileNotFoundError(
            f"No metrics.json found under {experiment_dir}. "
            f"Expected seedN/eval/hH/metrics.json (or legacy eval_hH_*_seedN/)."
        )
    return dict(sorted(found.items()))


def extract_headlines(payload: dict) -> dict[str, Optional[float]]:
    out: dict[str, Optional[float]] = {}
    for section, field in HEADLINE:
        key = f"{section}.{field}"
        out[key] = _finite(_get(payload, f"{section}.{field}"))
    n_samples = _get(payload, "pooled.model.regression.n_samples")
    out["n_samples"] = float(n_samples) if n_samples is not None else None
    n_folds = _get(payload, "training_context.n_folds")
    out["n_folds"] = float(n_folds) if n_folds is not None else None
    return out


def fold_metric_map(payload: dict, metric: str = FOLD_METRIC) -> dict[int, float]:
    rows = _get(payload, "per_fold.model") or []
    out: dict[int, float] = {}
    for row in rows:
        try:
            fold_idx = int(row["fold_idx"])
        except (KeyError, TypeError, ValueError):
            continue
        value = _finite(_get(row, f"regression.{metric}"))
        if value is not None:
            out[fold_idx] = value
    return out


def aggregate_experiment(experiment_dir: Path) -> dict:
    by_seed = discover_metrics(experiment_dir)
    horizons = sorted({h for seeds in by_seed.values() for h in seeds})
    seeds = list(by_seed)

    per_horizon: dict[str, dict] = {}
    for horizon in horizons:
        seed_payloads: dict[int, dict] = {}
        for seed, h_map in by_seed.items():
            if horizon not in h_map:
                continue
            with h_map[horizon].open() as fh:
                seed_payloads[seed] = json.load(fh)
        if not seed_payloads:
            continue

        headlines_by_seed = {s: extract_headlines(p) for s, p in seed_payloads.items()}
        keys = sorted({k for h in headlines_by_seed.values() for k in h})
        pooled = {
            key: mean_std([headlines_by_seed[s].get(key) for s in sorted(seed_payloads)
                           if headlines_by_seed[s].get(key) is not None])
            for key in keys
        }

        # Per-fold metric, averaged across seeds that have that fold.
        fold_values: dict[int, list[float]] = defaultdict(list)
        for payload in seed_payloads.values():
            for fold_idx, value in fold_metric_map(payload).items():
                fold_values[fold_idx].append(value)
        fold_means = {idx: statistics.mean(vals) for idx, vals in sorted(fold_values.items())}

        per_horizon[str(horizon)] = {
            "seeds": sorted(seed_payloads),
            "n_seeds": len(seed_payloads),
            "metrics_json": {str(s): str(by_seed[s][horizon]) for s in seed_payloads},
            "pooled": pooled,
            "per_seed": {str(s): headlines_by_seed[s] for s in sorted(seed_payloads)},
            "fold_target_pearson_ic_mean_across_seeds": fold_means,
        }

    manifests = []
    for seed in seeds:
        manifest_path = experiment_dir / f"seed{seed}" / "run_config.json"
        if manifest_path.is_file():
            with manifest_path.open() as fh:
                manifests.append({"seed": seed, "identity": json.load(fh).get("identity")})

    return {
        "experiment_dir": str(experiment_dir),
        "seeds": seeds,
        "horizons": horizons,
        "manifests": manifests,
        "per_horizon": per_horizon,
    }


def compare_experiments(agg_a: dict, agg_b: dict, name_a: str, name_b: str) -> dict:
    """Paired test on fold-mean target Pearson IC, per shared horizon."""
    out: dict[str, dict] = {}
    shared_h = sorted(set(agg_a["horizons"]) & set(agg_b["horizons"]))
    for horizon in shared_h:
        a = agg_a["per_horizon"][str(horizon)]["fold_target_pearson_ic_mean_across_seeds"]
        b = agg_b["per_horizon"][str(horizon)]["fold_target_pearson_ic_mean_across_seeds"]
        shared_folds = sorted(set(a) & set(b))
        va = [a[i] for i in shared_folds]
        vb = [b[i] for i in shared_folds]
        tests = _paired_tests(va, vb)
        tests["horizon"] = horizon
        tests["n_shared_folds"] = len(shared_folds)
        tests["metric"] = f"per_fold.model.regression.{FOLD_METRIC} (mean over seeds)"
        tests["mean_a"] = statistics.mean(va) if va else None
        tests["mean_b"] = statistics.mean(vb) if vb else None
        out[str(horizon)] = tests
    return {"a": name_a, "b": name_b, "per_horizon": out}


def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def render_markdown(name: str, agg: dict, compare: Optional[dict] = None) -> str:
    lines = [f"# {name} — cross-seed aggregate", ""]
    lines.append(f"Seeds: {', '.join(str(s) for s in agg['seeds']) or 'none'}")
    lines.append(f"Horizons: {', '.join(str(h) for h in agg['horizons']) or 'none'}")
    lines.append("")

    labels = {
        "pooled.model.regression.target_pearson_ic": "Target Pearson IC",
        "pooled.model.regression.realized_pearson_ic": "Realized Pearson IC",
        "pooled.model.regression.target_rank_ic": "Target rank IC",
        "pooled.model.regression.directional_accuracy": "Directional accuracy",
        "pooled.model.regression.mae_bp": "MAE (bp)",
        "pooled.model.regression.rmse_bp": "RMSE (bp)",
        "benchmark.model.vs_training_labels.corr": "Corr vs training labels",
        "benchmark.model.vs_training_labels.realization_bps": "Realization vs labels (bp)",
        "benchmark.model.vs_training_labels.abs_yhat_bps": "|ŷ| vs labels (bp)",
        "benchmark.model.vs_point_returns.corr": "Corr vs point returns",
        "benchmark.model.vs_point_returns.realization_bps": "Realization vs point (bp)",
        "benchmark.model.vs_point_returns.abs_yhat_bps": "|ŷ| vs point (bp)",
    }

    for horizon in agg["horizons"]:
        block = agg["per_horizon"][str(horizon)]
        lines.append(f"## Horizon {horizon}  (n_seeds={block['n_seeds']})")
        lines.append("")
        lines.append("| Metric | Mean | SD | Per seed |")
        lines.append("|---|---:|---:|---|")
        for key, label in labels.items():
            stats = block["pooled"].get(key, {})
            per = " / ".join(_fmt(v) for v in stats.get("values", []))
            lines.append(
                f"| {label} | {_fmt(stats.get('mean'))} | {_fmt(stats.get('std'))} | {per} |"
            )
        lines.append("")

    if compare:
        lines.append(f"## Paired comparison: {compare['a']} vs {compare['b']}")
        lines.append("")
        lines.append(
            "Fold-level target Pearson IC, averaged across seeds, then "
            "paired t-test (and Wilcoxon when n ≥ 10). Positive mean_diff "
            f"means {compare['a']} > {compare['b']}."
        )
        lines.append("")
        lines.append("| Horizon | Shared folds | Mean A | Mean B | Δ | t | p | Wilcoxon p |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for horizon, row in compare["per_horizon"].items():
            lines.append(
                f"| {horizon} | {row['n_shared_folds']} | {_fmt(row.get('mean_a'))} | "
                f"{_fmt(row.get('mean_b'))} | {_fmt(row.get('mean_diff'))} | "
                f"{_fmt(row.get('t_stat'))} | {_fmt(row.get('p_value'), 3)} | "
                f"{_fmt(row.get('wilcoxon_p'), 3)} |"
            )
        lines.append("")

    return "\n".join(lines)


def _resolve_experiment_dir(name: Optional[str], directory: Optional[str], root: Path) -> Path:
    if directory:
        return Path(directory).expanduser().resolve()
    if not name:
        raise ValueError("Pass --name or --dir")
    return (root / name).resolve()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name",
        action="append",
        dest="names",
        default=[],
        help="Experiment name (repeatable; a second name enables --compare).",
    )
    parser.add_argument("--dir", dest="dirs", action="append", default=[],
                        help="Explicit experiment directory (repeatable).")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Parent of named experiments (default: $TLOB_CKPT_DIR/TLOB).",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Paired fold-level test of the two named/dir experiments.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to write aggregate.json / .md (default: the experiment dir).",
    )
    args = parser.parse_args(argv)

    root = args.root or default_root()
    specs: list[tuple[str, Path]] = []
    for name in args.names:
        specs.append((name, _resolve_experiment_dir(name, None, root)))
    for directory in args.dirs:
        path = Path(directory).expanduser().resolve()
        specs.append((path.name, path))

    if not specs:
        parser.error("Pass at least one --name or --dir")
    if args.compare and len(specs) != 2:
        parser.error("--compare needs exactly two --name / --dir arguments")

    aggregates = []
    for name, path in specs:
        print(f"Aggregating {name} from {path}")
        agg = aggregate_experiment(path)
        aggregates.append((name, path, agg))
        out_dir = args.out_dir or path
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{name}_" if args.out_dir and len(specs) > 1 else ""
        json_path = out_dir / f"{prefix}aggregate.json"
        md_path = out_dir / f"{prefix}aggregate.md"
        with json_path.open("w") as fh:
            json.dump(agg, fh, indent=2)
        md = render_markdown(name, agg)
        md_path.write_text(md)
        print(md)
        print(f"Wrote {json_path}")
        print(f"Wrote {md_path}")

    if args.compare:
        (name_a, path_a, agg_a), (name_b, path_b, agg_b) = aggregates
        comparison = compare_experiments(agg_a, agg_b, name_a, name_b)
        out_dir = args.out_dir or path_a.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cmp_json = out_dir / f"compare_{name_a}_vs_{name_b}.json"
        cmp_md = out_dir / f"compare_{name_a}_vs_{name_b}.md"
        with cmp_json.open("w") as fh:
            json.dump(comparison, fh, indent=2)
        both = (
            render_markdown(name_a, agg_a)
            + "\n"
            + render_markdown(name_b, agg_b, compare=comparison)
        )
        cmp_md.write_text(both)
        print(render_markdown("comparison", agg_a, compare=comparison))
        print(f"Wrote {cmp_json}")
        print(f"Wrote {cmp_md}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
