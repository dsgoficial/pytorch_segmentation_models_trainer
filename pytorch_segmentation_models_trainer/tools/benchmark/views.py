# Adapted from geo-eval-harness, scripts/regen_leaderboard.py at
# aa5c12ccc3195c9a2f2b174b509cbc044d298a5d (https://github.com/torchgeo/geo-eval-harness).
# Copyright (c) 2025-2026 geo-eval-harness Contributors, MIT License.
# See LICENSES/geo-eval-harness-MIT.txt. Modifications Copyright (c) 2026
# Philipe Borba, distributed under GPL-2.0-or-later.
"""Select comparable protocols and aggregate repeated seeds before ranking."""

from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from ..runner_core import SummaryWriter
from . import ranking
from .stats import friedman_nemenyi

PROTOCOL = [
    "track",
    "backend",
    "task",
    "method",
    "bands",
    "normalization",
    "image_size",
    "epochs",
    "metric_name",
    "interpolation",
    "partition",
    "adaptation",
    "merge_val",
    "head_lr",
    "weight_decay",
    "decoder",
    "neck",
    "upsampler",
    "head_dropout",
    "backbone_lr",
    "lora_rank",
    "lora_alpha",
    "lora_last_blocks",
    "class_weights",
    "selection_metric",
    "early_stopping_patience",
    "c_range_start",
    "c_range_stop",
    "c_range_num",
]


def select_view(rows, view):
    """Filter a protocol and return mean seed scores plus models missing dataset coverage."""
    rows = rows.copy()
    datasets = view.get("datasets")
    for key, value in view.items():
        if key != "datasets":
            rows = rows[rows[key] == value]
    if datasets is None:
        datasets = rows.dataset.unique()
    rows = rows[rows.dataset.isin(datasets)].dropna(subset=["metric_value"])
    if rows.empty:
        return pd.DataFrame(columns=["model", "dataset", "metric", "score"]), []
    if any(rows[k].nunique(dropna=False) > 1 for k in PROTOCOL if k in rows):
        raise ValueError("View contains more than one protocol")
    scores = (
        rows.groupby(["name", "dataset", "metric_name", "seed"])
        .metric_value.mean()
        .groupby(level=[0, 1, 2])
        .mean()
        .reset_index()
    )
    counts = scores.groupby("name").dataset.nunique()
    excluded = counts[counts < len(set(datasets))].index.tolist()
    scores = scores[~scores.name.isin(excluded)].rename(
        columns={"name": "model", "metric_name": "metric", "metric_value": "score"}
    )
    scores["metric"] = scores.metric.str.lower().replace({"micro_map": "map"})
    return scores, excluded


def consolidate(completed, compare, root):
    """Write raw scores, comparable rankings, exclusions and optional test statistics."""
    from geo_eval_harness.results import load_results

    inputs = list(completed)
    if compare.get("reference_results"):
        directory = Path(compare["reference_results"])
        references = load_results(directory)
        if references.empty:
            raise ValueError(f"No reference CSVs in {directory}")
        inputs.append((references, "A", "harness", None))
    frames = []
    for path, track, backend, task in tqdm(inputs, desc="Reading benchmark results"):
        frame = path.copy() if isinstance(path, pd.DataFrame) else pd.read_csv(path)
        frame["track"], frame["backend"] = track, backend
        frame["task"] = task or frame.method.str.startswith("seg-").map(
            {True: "segmentation", False: "classification"}
        )
        frame["bands"] = frame.bands.replace({"red,green,blue": "rgb"})
        frame = frame.drop_duplicates(
            [
                "name",
                "dataset",
                "seed",
                "method",
                "metric_name",
                *[
                    k
                    for k in PROTOCOL
                    if k in frame and k not in ("method", "metric_name")
                ],
            ],
            keep="last",
        )
        frames.append(frame)
    summary = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(
            columns=["name", "dataset", "method", "metric_name", "metric_value", "seed"]
        )
    )
    if not summary.empty:
        seed_keys = ["name", "dataset", *[key for key in PROTOCOL if key in summary]]
        by_seed = summary.groupby(
            seed_keys + ["seed"], dropna=False
        ).metric_value.mean()
        aggregates = by_seed.groupby(level=seed_keys, dropna=False).agg(
            seed_mean="mean", seed_std="std", seed_count="count"
        )
        summary = summary.merge(aggregates, on=seed_keys)
    summary.to_csv(root / "summary.csv", index=False)
    rankings, exclusions, tests = [], [], []
    for index, view in enumerate(compare.get("views", [])):
        if summary.empty:
            break
        selection = summary
        for key, value in view.items():
            if key != "datasets":
                selection = selection[selection[key] == value]
        for group, rows in selection.groupby(
            [k for k in PROTOCOL if k in selection], dropna=False
        ):
            protocol = dict(zip([k for k in PROTOCOL if k in selection], group))
            scores, excluded = select_view(rows, view)
            exclusions.extend(dict(protocol, view=index, model=m) for m in excluded)
            if scores.empty:
                continue
            metric = protocol["metric_name"]
            settings = compare.get("metrics", {}).get(metric)
            bench = ranking._load_bench(scores, settings)
            for agg in compare.get("aggregations", ["avg_rank"]):
                fn = {
                    "avg_rank": ranking.avg_rank,
                    "elo": ranking.elo,
                    "improvability": ranking.improvability,
                }[agg]
                rankings.extend(
                    dict(protocol, view=index, aggregation=agg, **r) for r in fn(bench)
                )
            for test in compare.get("tests", []):
                if test != "friedman_nemenyi":
                    raise ValueError(f"Unknown test: {test}")
                matrix = bench.scores_.T
                if protocol["track"] == "B":
                    matrix = matrix.groupby(
                        matrix.index.str.replace(r"__f[0-9]+$", "", regex=True)
                    ).mean()
                result = friedman_nemenyi(
                    matrix, root / f"critical_difference_{index}_{len(tests)}.png"
                )
                tests.append(dict(protocol, view=index, **result))
    for name, records, columns in [
        ("ranking", rankings, ["view", "aggregation", "model", "overall"]),
        ("exclusions", exclusions, ["view", "model"]),
        ("statistics", tests, ["view", "p_value", "critical_difference"]),
    ]:
        if records:
            columns = list(dict.fromkeys(key for row in records for key in row))
        SummaryWriter.write(root / f"{name}.csv", columns, records)
