"""Contracts for the optional benchmark integration."""

from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("geo_eval_harness")
from geo_eval_harness.bands import BandSpec
from geo_eval_harness.config.run import load_run_config
from pytorch_segmentation_models_trainer.tools.benchmark.benchmark_runner import (
    BenchmarkRunner,
)
from pytorch_segmentation_models_trainer.tools.benchmark.bench_model import (
    SmtBenchModel,
)
from pytorch_segmentation_models_trainer.tools.benchmark.views import select_view


def test_public_plan(tmp_path):
    cfg = OmegaConf.load("conf/examples/benchmark_runner.yaml")
    cfg.benchmark_runner.output_base_dir = str(tmp_path)
    plan = BenchmarkRunner(cfg).plan().pipeline
    assert [s.gpus for s in plan.steps] == [0, 0]
    step = plan.steps[-1]
    assert step.depends_on == [plan.steps[0].name]
    run = load_run_config(tmp_path / "configs" / f"{step.name}.yaml")
    assert run.model.name == "rcf" and run.datasets == ["m-eurosat"]


def test_encoder(tmp_path):
    config = tmp_path / "model.yaml"
    config.write_text(
        "_target_: segmentation_models_pytorch.Unet\nencoder_name: resnet34\nencoder_weights: null\n"
    )
    bands = [BandSpec("aerial", n, n, 0, 1, 0, 255) for n in ("red", "green", "blue")]
    model = SmtBenchModel(bands, model_config=config).eval()
    assert all(not p.requires_grad for p in model.parameters())
    for batch in (1, 2):
        x = torch.randn(batch, 3, 32, 32, requires_grad=True)
        features = model(x)
        assert features.shape == (batch, 512) and features.dtype == torch.float32
        features.sum().backward()
        assert x.grad is not None
    model.enable_full_finetune()
    assert all(p.requires_grad for p in model.parameters())
    assert "layer4" in dict(model.backbone.named_modules())
    with pytest.raises(ValueError, match="bands"):
        SmtBenchModel(bands[::-1], model_config=config)


def test_seed_aggregation():
    rows = pd.DataFrame(
        [
            dict(
                name=m,
                dataset=d,
                seed=s,
                method="knn5",
                metric_name="accuracy",
                metric_value=v,
                bands="rgb",
                normalization="identity",
                image_size=32,
            )
            for m, d, s, v in [
                ("a", "x", 0, 0.2),
                ("a", "x", 1, 0.6),
                ("a", "y", 0, 0.3),
                ("b", "x", 0, 0.9),
            ]
        ]
    )
    frame, excluded = select_view(rows, {"method": "knn5"})
    assert excluded == ["b"]
    assert list(frame.score) == pytest.approx([0.4, 0.3])


class Tiles(torch.utils.data.Dataset):
    """Small reproducible raw training tiles for the offline CPU contract."""

    def __init__(self, offset=0, **kwargs):
        self.offset = offset

    def __len__(self):
        return 4

    def __getitem__(self, index):
        mask = torch.arange(32 * 32).reshape(32, 32) % 2
        return {
            "image": mask.expand(3, -1, -1).float() + index + self.offset,
            "mask": mask,
            "label": index % 2,
        }


def test_private_segmentation(tmp_path):
    from pytorch_segmentation_models_trainer.tools.benchmark.eval_worker import evaluate

    model = tmp_path / "model.yaml"
    model.write_text(
        "_target_: segmentation_models_pytorch.Unet\nencoder_name: resnet18\nencoder_weights: null\n"
    )
    ds = {
        "name": "tiles",
        "task": "segmentation",
        "num_classes": 2,
        "bands": [{"name": n, "sensor": "aerial"} for n in ("red", "green", "blue")],
    }
    for i, s in enumerate(("train", "val", "test")):
        ds[s + "_dataset"] = {"_target_": __name__ + ".Tiles", "offset": i}
    cfg = OmegaConf.create(
        {
            "benchmark_runner": {
                "private": [ds],
                "output_base_dir": str(tmp_path),
                "models": [
                    {
                        "name": "random",
                        "target": "pytorch_segmentation_models_trainer.tools.benchmark.SmtBenchModel",
                        "kwargs": {"model_config": str(model)},
                        "segmentation_layers": ["layer2"],
                    }
                ],
                "run": {
                    "input": {"image_size": 32},
                    "segmentation": {"head": "linear", "epochs": 1, "batch_size": 2},
                    "runtime": {"device": "cpu", "workers": 0, "batch_size": 2},
                },
            }
        }
    )
    step = BenchmarkRunner(cfg).plan().pipeline.steps[-1]
    payload = OmegaConf.load(Path(step.config_dir) / (step.name + ".yaml"))
    evaluate(payload)
    rows = pd.read_csv(payload.run.output.file)
    assert rows.method.tolist() == ["seg-linear"]
    assert rows.metric_value.between(0, 1).all() and rows.n_train.tolist() == [4]


def test_native_worker(tmp_path):
    from pytorch_segmentation_models_trainer.tools.benchmark.eval_worker import evaluate

    model = tmp_path / "training.yaml"
    OmegaConf.save(
        OmegaConf.create(
            {
                "model": {
                    "_target_": "torch.nn.Conv2d",
                    "in_channels": 3,
                    "out_channels": 2,
                    "kernel_size": 1,
                },
                "optimizer": {"_target_": "torch.optim.Adam", "lr": 0.001},
                "loss": {"_target_": "torch.nn.CrossEntropyLoss"},
                "hyperparameters": {"batch_size": 2},
                "add_final_metrics_callback": False,
                "pl_trainer": {
                    "accelerator": "cpu",
                    "max_epochs": 1,
                    "enable_checkpointing": False,
                    "enable_progress_bar": False,
                },
            }
        ),
        model,
    )
    ds = {
        "name": "tiles",
        "task": "segmentation",
        "num_classes": 2,
        "backends": ["native"],
        "bands": [{"name": n} for n in ("red", "green", "blue")],
    }
    for s in ("train", "val", "test"):
        ds[s + "_dataset"] = {
            "_target_": __name__ + ".Tiles",
            "data_loader": {"num_workers": 0, "shuffle": False},
        }
    runner = BenchmarkRunner(
        OmegaConf.create(
            {
                "benchmark_runner": {
                    "private": [ds],
                    "output_base_dir": str(tmp_path),
                    "models": [{"name": "net", "native_config": str(model)}],
                    "run": {"runtime": {"device": "cpu"}},
                }
            }
        )
    )
    step = runner.plan().pipeline.steps[-1]
    result = pd.read_csv(
        evaluate(OmegaConf.load(Path(step.config_dir) / (step.name + ".yaml")))
    )
    assert result.method.tolist() == ["native"] and result.metric_name.tolist() == [
        "loss"
    ]
    assert result.n_test.tolist() == [4]


@pytest.mark.skipif(
    __import__("os").environ.get("SMT_DOWNLOAD_BENCHMARK") != "1",
    reason="downloads m-eurosat",
)
def test_public_download_resume(tmp_path):
    cfg = OmegaConf.load("conf/examples/benchmark_runner.yaml")
    cfg.benchmark_runner.output_base_dir = str(tmp_path)
    cfg.benchmark_runner.data_root = str(tmp_path)
    runner = BenchmarkRunner(cfg)
    first = runner.run()
    assert all(r["status"] == "done" for r in first)
    assert runner.run() == first
    assert not pd.read_csv(tmp_path / "summary.csv").empty


def test_optional_cost_steps(tmp_path):
    cfg = OmegaConf.load("conf/examples/benchmark_runner.yaml")
    cfg.benchmark_runner.output_base_dir = str(tmp_path)
    cfg.benchmark_runner.public.cost = ["profile", "flops"]
    steps = BenchmarkRunner(cfg).plan().pipeline.steps
    for action in ("profile", "flops"):
        step = next(s for s in steps if s.name == action + "__rcf")
        assert action in step.command
        assert OmegaConf.load(step.command[-1]).model.name == "rcf"


def test_statistics_and_ranks(tmp_path):
    from pytorch_segmentation_models_trainer.tools.benchmark.views import consolidate

    data = [
        dict(
            name=m,
            dataset=f"d{i}",
            method="seg-linear",
            metric_name="mIoU",
            bands="red,green,blue",
            normalization="identity",
            image_size=32,
            epochs=1,
            seed=seed,
            metric_value=score,
        )
        for m, score in zip("abc", [0.1, 0.5, 0.9])
        for i in range(7)
        for seed in [0, 1]
    ]
    path = tmp_path / "input.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    consolidate(
        [(path, "B", "harness", "segmentation")],
        {
            "views": [{"bands": "rgb"}],
            "aggregations": ["avg_rank", "elo", "improvability"],
            "tests": ["friedman_nemenyi"],
        },
        tmp_path,
    )
    ranks = pd.read_csv(tmp_path / "ranking.csv")
    assert len(ranks) == 9 and ranks.iloc[0].model == "c"
    assert pd.read_csv(tmp_path / "statistics.csv").p_value[0] < 0.05
    assert list(tmp_path.glob("critical_difference*.png"))


def test_folds_and_protocol_errors(tmp_path):
    from pytorch_segmentation_models_trainer.tools.benchmark.matrix import expand

    csv = tmp_path / "tiles.csv"
    pd.DataFrame({"image": ["a", "b", "c", "d"]}).to_csv(csv, index=False)
    ds = dict(
        name="private",
        task="segmentation",
        test_dataset={"x": 1},
        dataset={"x": 0},
        backends=["native", "harness"],
        kfold={"input_csv_path": str(csv), "n_splits": 2},
    )
    cfg = dict(
        private=[ds],
        public={},
        models=[{"name": "net/v1", "native_config": "model.yaml"}],
        seeds=[0, 1],
    )
    specs = list(expand(cfg, tmp_path))
    assert len({s.name for s in specs}) == 8
    assert all(Path(s.splits["train"]["input_csv_path"]).is_file() for s in specs)
    ds["backends"] = ["invalid"]
    with pytest.raises(ValueError, match="backend"):
        list(expand(cfg, tmp_path))
    ds["task"] = "invalid"
    with pytest.raises(ValueError, match="task"):
        list(expand(cfg, tmp_path))


def test_classification_pipeline_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path.cwd()))
    ds = dict(
        name="labels",
        task="classification",
        num_classes=2,
        bands=[{"sensor": "aerial", "name": n} for n in ["red", "green", "blue"]],
    )
    for i, s in enumerate(("train", "val", "test")):
        ds[s + "_dataset"] = {"_target_": __name__ + ".Tiles", "offset": i}
    cfg = OmegaConf.create(
        {
            "benchmark_runner": {
                "models": [{"name": "rcf", "kwargs": {"features": 16}}],
                "output_base_dir": str(tmp_path),
                "private": [ds],
                "pipeline": {"on_error": "stop"},
                "run": {
                    "input": {"image_size": 32},
                    "runtime": {"device": "cpu", "workers": 0},
                    "classification": {
                        "methods": ["knn"],
                        "knn_k": 1,
                        "bootstrap_samples": 2,
                    },
                },
            }
        }
    )
    runner = BenchmarkRunner(cfg)
    from pytorch_segmentation_models_trainer.main import main

    first = main(OmegaConf.merge(cfg, {"mode": "run-benchmark"}))
    assert all(r["status"] == "done" for r in first)
    assert runner.run() == first
    assert pd.read_csv(tmp_path / "summary.csv").metric_name.tolist() == ["accuracy"]
    worker = OmegaConf.load(next((tmp_path / "configs").glob("*.yaml")))
    from pytorch_segmentation_models_trainer.tools.benchmark.eval_worker import evaluate

    assert len(pd.read_csv(evaluate(worker))) == 1


def test_layers_and_lightning_checkpoint(tmp_path):
    from pytorch_segmentation_models_trainer.main import main
    from pytorch_segmentation_models_trainer.tools.benchmark.bench_model import (
        load_smt_encoder,
        native_model_with_encoder,
    )
    import segmentation_models_pytorch as smp

    model = smp.Unet(encoder_name="resnet18", encoder_weights=None)
    ckpt = tmp_path / "lightning.ckpt"
    torch.save(
        {
            "state_dict": {
                "model.encoder." + k: v for k, v in model.encoder.state_dict().items()
            },
            "hyper_parameters": {"cfg": OmegaConf.create({"a": 1})},
        },
        ckpt,
    )
    config = tmp_path / "model.yaml"
    node = {
        "_target_": "segmentation_models_pytorch.Unet",
        "encoder_name": "resnet18",
        "encoder_weights": None,
    }
    OmegaConf.save(OmegaConf.create(node), config)
    native = native_model_with_encoder(node, ckpt)
    assert torch.equal(native.encoder.conv1.weight, model.encoder.conv1.weight)
    shapes = main(
        OmegaConf.create(
            {
                "mode": "benchmark-layers",
                "benchmark_layers": {
                    "model_config": str(config),
                    "encoder_checkpoint": str(ckpt),
                    "input_shape": [3, 32, 32],
                },
            }
        )
    )
    assert shapes["layer4"] == (1, 512, 1, 1)
    torch.save(model.encoder.state_dict(), ckpt)
    assert torch.equal(
        load_smt_encoder(config, ckpt).conv1.weight, model.encoder.conv1.weight
    )


def test_optional_dependency(monkeypatch):
    import sys
    from pytorch_segmentation_models_trainer.tools import benchmark

    with pytest.raises(ValueError, match="Expected"):
        benchmark.require_harness("wrong")
    monkeypatch.setitem(sys.modules, "geo_eval_harness", None)
    with pytest.raises(ImportError, match="pip install"):
        benchmark.require_harness()


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"public": {"datasets": ["unknown"]}}, "Unknown public dataset"),
        ({"seeds": [0, 0]}, "Duplicate"),
        ({"run": {"runtime": {"device": "auto"}}}, "explicitly"),
        ({"models": []}, "empty"),
        ({"public": {"datasets": ["loveda"], "cost": ["bad"]}}, "Unknown cost"),
    ],
)
def test_invalid_plan(tmp_path, change, error):
    cfg = OmegaConf.load("conf/examples/benchmark_runner.yaml")
    cfg.benchmark_runner.output_base_dir = str(tmp_path)
    for key, value in change.items():
        cfg.benchmark_runner[key] = value
    with pytest.raises(ValueError, match=error):
        BenchmarkRunner(cfg).plan()


def test_comparison_edge_cases(tmp_path):
    from pytorch_segmentation_models_trainer.tools.benchmark.stats import (
        friedman_nemenyi,
    )
    from pytorch_segmentation_models_trainer.tools.benchmark.views import consolidate
    from pytorch_segmentation_models_trainer.tools.benchmark.ranking import (
        _load_bench,
        avg_rank,
    )

    rows = pd.DataFrame(
        [
            dict(
                name="a",
                dataset="x",
                method="native",
                metric_name="loss",
                metric_value=0.3,
                seed=0,
                bands="rgb",
            ),
            dict(
                name="b",
                dataset="x",
                method="native",
                metric_name="loss",
                metric_value=0.6,
                seed=0,
                bands="rgb",
            ),
        ]
    )
    mixed = rows.copy()
    mixed.loc[0, "bands"] = "all"
    with pytest.raises(ValueError, match="protocol"):
        select_view(mixed, {})
    assert select_view(rows, {"bands": "all"})[0].empty
    frame, _ = select_view(rows, {})
    assert (
        avg_rank(_load_bench(frame, {"bounds": [0, 1], "direction": "min"}))[0]["model"]
        == "a"
    )
    with pytest.raises(ValueError, match="bounds"):
        _load_bench(frame, {"bounds": [1, 0], "direction": "min"})
    assert friedman_nemenyi(pd.DataFrame([[0.2, 0.3]]), None)["p_value"] is None
    assert friedman_nemenyi(pd.DataFrame([[1, 1, 1], [2, 2, 2]]), None)["p_value"] == 1
    refs = tmp_path / "ref"
    refs.mkdir()
    with pytest.raises(ValueError, match="No reference CSVs"):
        consolidate([], {"reference_results": str(refs)}, tmp_path)
    consolidate([], {"views": [{}]}, tmp_path)
    rows.assign(metric_name="accuracy").to_csv(refs / "model.csv", index=False)
    consolidate(
        [],
        {"reference_results": str(refs), "views": [{"datasets": ["unmeasured"]}]},
        tmp_path,
    )
    with pytest.raises(ValueError, match="Unknown test"):
        consolidate(
            [],
            {"reference_results": str(refs), "tests": ["unknown"], "views": [{}]},
            tmp_path,
        )


def test_tile_validation(monkeypatch):
    from pytorch_segmentation_models_trainer.tools.benchmark import eval_worker

    def node(**extras):
        return OmegaConf.create({"_target_": __name__ + ".Tiles", **extras})

    with pytest.raises(ValueError, match="Normalize"):
        eval_worker._RawTiles(node(transform="Normalize"), "segmentation", 3, None)
    with pytest.raises(ValueError, match="shape"):
        eval_worker._RawTiles(node(), "segmentation", 1, None)[0]
    monkeypatch.setattr(eval_worker, "instantiate", lambda *args, **kw: [])
    with pytest.raises(ValueError, match="nonempty"):
        eval_worker._RawTiles(node(), "segmentation", 3, None)


def test_private_worker_errors(tmp_path, monkeypatch):
    from pytorch_segmentation_models_trainer.tools.benchmark import eval_worker
    from pytorch_segmentation_models_trainer.main import main

    cfg = OmegaConf.create(
        dict(
            mode="benchmark-eval",
            backend="harness",
            dataset={
                "name": "x",
                "bands": [{"name": "red"}],
                "task": "classification",
                "num_classes": 2,
            },
            fold=0,
            run={
                "model": {"name": "rcf"},
                "datasets": ["x"],
                "runtime": {"device": "cpu"},
                "output": {"file": str(tmp_path / "x.csv")},
            },
        )
    )
    with pytest.raises(ValueError, match="bands"):
        main(cfg)
    monkeypatch.setattr(eval_worker, "_harness_rows", lambda *args: [])
    with pytest.raises(ValueError, match="No test metrics"):
        main(cfg)


def test_gpu_plan_and_shared_cost(tmp_path):
    cfg = OmegaConf.load("conf/examples/benchmark_runner.yaml")
    cfg.benchmark_runner.output_base_dir = str(tmp_path)
    cfg.benchmark_runner.public.cost = ["profile"]
    cfg.benchmark_runner.seeds = [0, 1]
    cfg.benchmark_runner.run.runtime.device = "cuda:3"
    cfg.benchmark_runner.pipeline = {"resources": {"gpus": [{"id": 3, "vram_gb": 24}]}}
    steps = BenchmarkRunner(cfg).plan().pipeline.steps
    assert [s.name for s in steps].count("profile__rcf") == 1
    assert steps[-1].gpus == 1 and steps[-1].vram_gb is None
    assert (
        load_run_config(tmp_path / "configs" / f"{steps[-1].name}.yaml").runtime.device
        == "cuda:0"
    )


def test_native_model_only_config_and_checkpoint(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from geo_eval_harness.config.run import validate_run_config
    from pytorch_segmentation_models_trainer.tools.benchmark.eval_worker import (
        _native_rows,
    )
    from pytorch_segmentation_models_trainer import train as smt_train

    base = tmp_path / "training.yaml"
    model = tmp_path / "model.yaml"
    base.write_text("pl_trainer: {accelerator: cpu}\n")
    model.write_text("_target_: segmentation_models_pytorch.Unet\n")
    cfg = OmegaConf.create(
        {
            "native_config": str(model),
            "splits": {},
            "dataset": {
                "training_config": str(base),
                "bands": [{"name": "red"}],
                "num_classes": 2,
            },
        }
    )
    trainer = MagicMock()
    trainer.callback_metrics = {"test/accuracy": 0.8, "ignored": 0.1}
    mocked_train = MagicMock(return_value=trainer)
    monkeypatch.setattr(smt_train, "train", mocked_train)
    run = validate_run_config(
        {
            "datasets": ["tiles"],
            "model": {"name": "net", "kwargs": {"encoder_checkpoint": "local.ckpt"}},
        }
    )
    assert _native_rows(cfg, run, "tiles")[0]["metric_value"] == 0.8
    assert mocked_train.call_args.args[0].model.encoder_checkpoint == "local.ckpt"
