"""Evaluate one private split in an isolated pipeline process."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from . import require_harness
from pytorch_segmentation_models_trainer.tools.compute_dataset_stats import (
    compute_stats,
)


class _RawTiles(Dataset):
    def __init__(self, node, task, channels, transform):
        if "Normalize" in OmegaConf.to_yaml(node):
            raise ValueError(
                "Private harness tiles require raw images without Normalize"
            )
        self.source = instantiate(node, _recursive_=False)
        if not len(self.source):
            raise ValueError("Benchmark splits must be nonempty")
        self.key = "mask" if task == "segmentation" else "label"
        self.channels = channels
        self.transform = transform

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        raw = self.source[index]
        image = torch.as_tensor(raw["image"]).float()
        if image.ndim != 3 or image.shape[0] != self.channels:
            raise ValueError("Expected raw image with shape (bands, height, width)")
        sample = {"image": image, self.key: torch.as_tensor(raw[self.key]).long()}
        return self.transform(sample) if self.transform else sample


def _harness_rows(cfg, run, dataset):
    from geo_eval_harness import main as api
    from geo_eval_harness.bands import BandSpec
    from geo_eval_harness.config.presets import resolve_run_config
    from geo_eval_harness.datasets.loading import _ResizeTransform
    from geo_eval_harness.knn import resolve_knn_device
    from geo_eval_harness.resume import (
        plan_dataset_run,
        resume_config_hash,
        ResumeState,
    )

    run, preset = resolve_run_config(run, dataset)
    ds = cfg.dataset
    info = SimpleNamespace(
        name=dataset,
        task=ds.task,
        num_classes=ds.num_classes,
        multilabel=ds.get("multilabel", False),
    )
    names = [b.name for b in ds.bands]
    requested = run.input.bands
    if requested == "rgb":
        requested = ["red", "green", "blue"]
    if requested != "all" and requested != names:
        raise ValueError(f"Private dataset bands {names} differ from input.bands")
    resize = (
        _ResizeTransform(run.input.image_size, run.input.interpolation)
        if run.input.image_size
        else None
    )
    loaders = {}
    for split, node in cfg.splits.items():
        tiles = _RawTiles(node, ds.task, len(names), resize)
        loaders[split] = DataLoader(
            tiles,
            batch_size=run.runtime.batch_size,
            num_workers=run.runtime.workers,
            shuffle=split == "train",
        )
    loaders = api.LoaderSplits(**loaders)
    train = loaders.train.dataset
    raw_train = _RawTiles(cfg.splits.train, ds.task, len(names), None)
    stats = compute_stats(
        raw_train, run.runtime.batch_size, run.runtime.workers, include_range=True
    )
    bands = [
        BandSpec(
            **dict({"source_name": band.name}, **dict(band)),
            mean=mean,
            std=std,
            min=low,
            max=high,
        )
        for band, (mean, std, low, high) in zip(ds.bands, zip(*stats), strict=True)
    ]
    info.resolve_band_specs = lambda _: bands
    model = api.instantiate_dataset_model(
        run, preset, info, train, torch.device(run.runtime.device)
    )
    meta = api.dataset_metadata(
        run, dataset, info, preset, resume_config_hash(run, preset, task=ds.task)
    )
    meta["normalization"] = model.effective_normalization
    if ds.task == "segmentation":
        return [
            row
            for rows in api.run_segmentation(run, model, loaders, meta)
            for row in rows
        ]
    plan = plan_dataset_run(run, info, meta, ResumeState(set(), {}))
    if not plan.skip_knn:
        plan = replace(
            plan,
            knn_device=resolve_knn_device(
                run.classification.knn_device, run.runtime.device
            ),
        )
    return [
        row
        for rows, _, _ in api.run_classification(
            run, plan, model, loaders, meta, strict=True
        )
        for row in rows
    ]


def _native_rows(cfg, run, dataset):
    from geo_eval_harness.results import EvaluationResult
    from pytorch_segmentation_models_trainer.train import train

    training = OmegaConf.load(cfg.native_config)
    if "pl_trainer" not in training:
        base = OmegaConf.load(cfg.dataset.training_config)
        base.model = training.get("model", training)
        training = base
    model_target = training.model._target_
    checkpoint = run.model.kwargs.get("encoder_checkpoint")
    if checkpoint:
        training.model = {
            "_target_": __package__ + ".bench_model.native_model_with_encoder",
            "model": OmegaConf.to_container(training.model, resolve=True),
            "encoder_checkpoint": checkpoint,
        }
    for split, node in cfg.splits.items():
        key = split + "_dataset"
        training[key] = OmegaConf.merge(training.get(key, {}), node)
    training.seed = run.runtime.seed
    training.pl_trainer.default_root_dir = run.output.directory
    training.pl_trainer.accelerator = (
        "gpu" if run.runtime.device.startswith("cuda") else run.runtime.device
    )
    training.pl_trainer.devices = 1
    trainer = train(training)
    module = trainer.lightning_module
    rows = []
    for key, value in trainer.callback_metrics.items():
        if key.startswith("test/") or key.endswith("/test"):
            metric = key.removeprefix("test/").removesuffix("/test")
            rows.append(
                EvaluationResult(
                    dataset=dataset,
                    method="native",
                    metric_name=metric,
                    metric_value=float(value),
                    ci_lower=None,
                    ci_upper=None,
                    feature_dim=None,
                    n_train=len(module.train_ds),
                    n_val=len(module.val_ds),
                    n_test=len(module.test_ds),
                    seed=run.runtime.seed,
                    model=model_target,
                    name=run.model.name,
                    normalization="native",
                    image_size=None,
                    interpolation="",
                    partition="default",
                    bands=",".join(b.name for b in cfg.dataset.bands),
                    num_classes=cfg.dataset.num_classes,
                    config_hash="",
                    c_range_start=None,
                    c_range_stop=None,
                    c_range_num=0,
                    merge_val=False,
                    bootstrap=0,
                    epochs=str(trainer.max_epochs),
                ).to_row()
            )
    return rows


def evaluate(cfg):
    """Run a private benchmark-eval config and publish its complete EvaluationResult CSV.

    Args:
        cfg: Generated config containing run, splits, dataset, backend and fold.

    Returns:
        Path to the completed CSV.

    Example YAML (written by BenchmarkRunner into ``configs/``):
        mode: benchmark-eval
        backend: harness
        fold: 0
        dataset: {name: tiles, task: segmentation, num_classes: 6, bands: [...]}
        splits: {train: {...}, val: {...}, test: {...}}
        run: {model: {name: timm/resnet34}, datasets: [tiles], output: {file: result.csv}}
        native_config: null
    """
    require_harness()
    from geo_eval_harness.config.run import validate_run_config
    from geo_eval_harness.results import append_rows_atomic
    from pytorch_segmentation_models_trainer.utils.seed_utils import set_training_seed

    run = validate_run_config(OmegaConf.to_container(cfg.run, resolve=True))
    set_training_seed(run.runtime.seed)
    dataset = (
        cfg.dataset.name if cfg.fold is None else f"{cfg.dataset.name}__f{cfg.fold}"
    )
    worker = {"native": _native_rows, "harness": _harness_rows}[cfg.backend]
    rows = worker(cfg, run, dataset)
    if not rows:
        raise ValueError(f"No test metrics for {dataset}")
    path = Path(run.output.file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        append_rows_atomic(str(staged), rows)
        staged.replace(path)
    return path
