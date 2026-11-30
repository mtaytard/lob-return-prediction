"""Walk-forward evaluation helpers.

Strictly read-only utilities. Nothing in this package trains, optimises
or mutates model state. Everything operates on parquet/JSON artefacts
produced by run_walkforward.py.

Modules:
    metrics  -- per-class, classification, and PnL "realization" helpers
                that match the previous PhD-project convention 1:1.
    regimes  -- regime tagging: vol quartile, hour-of-day, trend regime,
                fold position. Also a loader for custom regimes files.
"""
