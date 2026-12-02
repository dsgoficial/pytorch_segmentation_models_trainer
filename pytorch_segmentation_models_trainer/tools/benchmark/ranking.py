# Adapted from geo-eval-harness, scripts/regen_leaderboard.py at
# aa5c12ccc3195c9a2f2b174b509cbc044d298a5d (https://github.com/torchgeo/geo-eval-harness).
# Copyright (c) 2025-2026 geo-eval-harness Contributors, MIT License.
# See LICENSES/geo-eval-harness-MIT.txt. Modifications Copyright (c) 2026
# Philipe Borba, distributed under GPL-2.0-or-later.
"""Rank complete benchmark matrices with evaluma."""

import pandas as pd

METRIC_BOUNDS = {"accuracy": (0.0, 1.0), "map": (0.0, 1.0), "miou": (0.0, 1.0)}
DEFAULT_RANDOM_SEED = 0


def _load_bench(frame: pd.DataFrame, settings=None) -> object:
    import evaluma

    if settings is not None:
        low, high = settings["bounds"]
        direction = settings["direction"]
        if not low < high or direction not in {"min", "max"}:
            raise ValueError(
                "Metric requires increasing bounds and direction min or max"
            )
        return evaluma.load_df(
            frame,
            norm_ref_low=low,
            norm_ref_high=high,
            metric_direction=dict.fromkeys(frame.dataset, direction),
        )
    return evaluma.load_df(
        frame[["model", "dataset", "metric", "score"]],
        metric_type_bounds=METRIC_BOUNDS,
        drop_incomplete=True,
    )


def avg_rank(bench: object) -> list[dict[str, object]]:
    """Return average dataset ranks, where lower is better."""
    scores = bench.scores_
    mean_ranks = scores.rank(ascending=False, axis=0).mean(axis=1).sort_values()
    return [
        {"model": model, "overall": float(rank)} for model, rank in mean_ranks.items()
    ]


def elo(
    bench: object,
    n_bootstrap: int = 1000,
    random_state: int | None = DEFAULT_RANDOM_SEED,
) -> list[dict[str, object]]:
    """Return ELO ratings and (when requested) bootstrap confidence intervals."""
    table = bench.elo_ranking(
        n_bootstrap=n_bootstrap, random_state=random_state
    ).table.sort_values("ELO", ascending=False)
    rows: list[dict[str, object]] = []
    for row in table.itertuples(index=False):
        ci_low = getattr(row, "CI_low", None)
        ci_high = getattr(row, "CI_high", None)
        has_ci = (
            ci_low is not None
            and ci_high is not None
            and not (pd.isna(ci_low) or pd.isna(ci_high))
        )
        rows.append(
            {
                "model": row.model,
                "overall": float(row.ELO),
                "overall_ci": (float(ci_low), float(ci_high)) if has_ci else None,
            }
        )
    return rows


def improvability(bench: object) -> list[dict[str, object]]:
    """Return mean percent error reduction to each dataset's best score."""
    table = bench.improvability_ranking().table.sort_values("improvability")
    return [
        {"model": row.model, "overall": float(row.improvability)}
        for row in table.itertuples(index=False)
    ]
