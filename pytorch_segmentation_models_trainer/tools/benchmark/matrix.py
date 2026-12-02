"""Expand the benchmark axes into resumable pipeline work units."""

import hashlib
from dataclasses import dataclass
from urllib.parse import quote

from omegaconf import OmegaConf
from pytorch_segmentation_models_trainer.config_definitions.kfold_config import (
    KFoldConfig,
)
from pytorch_segmentation_models_trainer.utils.spatial_kfold import SpatialKFoldSplitter


@dataclass(frozen=True)
class RunSpec:
    """One model, dataset, seed, backend and optional fold with its split definitions."""

    track: str
    model: dict
    dataset: dict
    seed: int
    backend: str
    fold: int | None
    splits: dict

    @property
    def name(self):
        """Return the stable pipeline state key."""
        parts = [self.track, self.model["name"], self.dataset["name"], f"s{self.seed}"]
        if self.track == "B":
            parts.append(self.backend)
        if self.fold is not None:
            parts.append(f"f{self.fold}")
        return "__".join(quote(p, safe="") for p in parts)


def expand(cfg, root):
    """Yield RunSpecs. Generate spatial folds once per dataset, shared across seeds."""
    datasets = [
        ("A", {"name": name}, None, {}) for name in cfg["public"].get("datasets", [])
    ]
    for ds in cfg["private"]:
        if ds["task"] not in ("classification", "segmentation"):
            raise ValueError(f"Unknown private task: {ds['task']}")
        test = ds["test_dataset"]
        if "kfold" in ds:
            k = OmegaConf.merge(OmegaConf.structured(KFoldConfig), ds["kfold"])
            folder = (
                root / ("folds__" + quote(ds["name"], safe="")) / k.save_fold_csvs_dir
            )
            with open(k.input_csv_path, "rb") as stream:
                fingerprint = hashlib.file_digest(stream, "sha256")
            fingerprint.update(OmegaConf.to_yaml(k, sort_keys=True).encode())
            folder = folder / fingerprint.hexdigest()[:16]
            pairs = [
                (folder / f"fold_{i}_train.csv", folder / f"fold_{i}_val.csv")
                for i in range(k.n_splits)
            ]
            ready = folder / ".complete"
            if not ready.exists() or not all(
                p.is_file() for pair in pairs for p in pair
            ):
                pairs = SpatialKFoldSplitter(k).generate_and_save_folds(
                    k.input_csv_path, folder
                )
                ready.touch()
            for i, (train, val) in enumerate(pairs):
                splits = {
                    s: dict(ds["dataset"], input_csv_path=str(p))
                    for s, p in zip(("train", "val"), (train, val))
                }
                datasets.append(("B", ds, i, dict(splits, test=test)))
        else:
            datasets.append(
                (
                    "B",
                    ds,
                    None,
                    {
                        "train": ds["train_dataset"],
                        "val": ds["val_dataset"],
                        "test": test,
                    },
                )
            )
    for track, ds, fold, splits in datasets:
        for model in cfg["models"]:
            allowed = model.get(
                "backends",
                ["harness", "native"] if "native_config" in model else ["harness"],
            )
            for backend in (
                ["harness"] if track == "A" else ds.get("backends", ["harness"])
            ):
                if backend not in ("native", "harness"):
                    raise ValueError(f"Unknown backend: {backend}")
                if backend in allowed:
                    for seed in cfg["seeds"]:
                        yield RunSpec(track, model, ds, seed, backend, fold, splits)
