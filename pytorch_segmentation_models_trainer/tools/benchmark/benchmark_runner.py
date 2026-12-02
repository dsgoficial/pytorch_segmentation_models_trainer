"""Plan benchmark steps for PipelineRunner and consolidate their results."""

import shlex
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from omegaconf import OmegaConf
from tqdm.auto import tqdm
from pytorch_segmentation_models_trainer.config_definitions.benchmark_runner_config import (
    BenchmarkRunnerConfig,
)
from pytorch_segmentation_models_trainer.tools.experiments_runner.pipeline_runner import (
    PipelineRunner,
)
from . import require_harness
from .matrix import expand


def _cost_step(action, name, evaluation, configs, output, run):
    from geo_eval_harness.config.profile import ProfileConfig
    from geo_eval_harness.config.flops import FlopsConfig

    common = {
        "model": run.model,
        "runtime": {"device": run.runtime.device, "seed": run.runtime.seed},
    }
    if action == "profile":
        settings = ProfileConfig(
            **common,
            dataset=run.datasets[0],
            input=run.input,
            output={"file": str(output / "profile.json")},
        )
    elif action == "flops":
        settings = FlopsConfig(**common, output={"file": str(output / "flops.csv")})
    else:
        raise ValueError(f"Unknown cost measurement: {action}")
    path = configs / f"{name}.yaml"
    OmegaConf.save(OmegaConf.create(settings.model_dump(mode="json")), path)
    return dict(
        evaluation,
        name=name,
        command=["geo-eval-harness", action, "--config", str(path)],
    )


class BenchmarkRunner:
    """Run public and private benchmarks from a Hydra benchmark_runner node.

    Plans one PipelineRunner step per model, dataset, seed, backend and fold,
    then consolidates completed CSVs into summary, ranking and statistics files.

    Args:
        cfg: Root config containing a ``benchmark_runner`` node
            (see ``BenchmarkRunnerConfig``).

    Example YAML:
        mode: run-benchmark
        benchmark_runner:
          models: [{name: rcf}]
          public: {datasets: [m-eurosat]}
          run:
            input: {bands: rgb, normalization: dataset, image_size: 224}
            runtime: {device: cpu, batch_size: 16, workers: 0}
    """

    def __init__(self, cfg, **kwargs):
        node = OmegaConf.to_container(cfg.benchmark_runner, resolve=True)
        self.cfg = OmegaConf.to_container(
            OmegaConf.merge(OmegaConf.structured(BenchmarkRunnerConfig), node)
        )
        require_harness(self.cfg["harness_version"])
        self.root = Path(self.cfg["output_base_dir"]).resolve()
        self.outputs = {}

    def plan(self):
        """Write per-step YAML and return the in-memory PipelineRunner configuration."""
        from geo_eval_harness.config.run import validate_run_config
        from geo_eval_harness.datasets import list_datasets
        from geo_eval_harness.datasets.loading import download_command

        cfg = self.cfg
        configs = self.root / "configs"
        configs.mkdir(parents=True, exist_ok=True)
        data_root = Path(cfg["data_root"]).resolve()
        data_root.mkdir(parents=True, exist_ok=True)
        # The harness looks up data/ relative to its subprocess working directory.
        downloads = defaultdict(set)
        for dataset in cfg["public"].get("datasets", []):
            if dataset not in list_datasets():
                raise ValueError(f"Unknown public dataset: {dataset}")
            command = shlex.split(download_command(dataset))
            downloads[command[2]].update(command[4:])
        download_keys = {
            family: "__".join(["download", family, *sorted(names)])
            for family, names in downloads.items()
        }
        steps = [
            dict(
                name=download_keys[family],
                gpus=0,
                command_cwd=str(data_root),
                command=["geo-eval-harness", "download", family]
                + (["--datasets", ",".join(sorted(names))] if names else []),
            )
            for family, names in downloads.items()
        ]
        pipeline = dict(cfg["pipeline"])
        vram = pipeline.pop("default_vram_gb", None)
        cost_steps = set()
        self.outputs.clear()
        for spec in tqdm(expand(cfg, self.root), desc="Planning benchmark", unit="run"):
            name = spec.name
            if name in self.outputs:
                raise ValueError(f"Duplicate benchmark step: {name}")
            output = self.root / "runs" / name
            path = output / "models" / "result.csv"
            model = {
                k: v for k, v in spec.model.items() if k in ("name", "target", "kwargs")
            }
            for key in ("model_config", "encoder_checkpoint"):
                if model.get("kwargs", {}).get(key):
                    model["kwargs"][key] = str(Path(model["kwargs"][key]).resolve())
            forced = (
                cfg["overwrite"] is True
                or isinstance(cfg["overwrite"], list)
                and name in cfg["overwrite"]
            )
            run = OmegaConf.merge(
                cfg["run"],
                {
                    "model": model,
                    "datasets": [spec.dataset["name"]],
                    "runtime": {"seed": spec.seed},
                    "output": {
                        "directory": str(output),
                        "file": str(path),
                        "resume": cfg["resume"] and not forced,
                    },
                },
            )
            if "segmentation_layers" in spec.model:
                OmegaConf.update(
                    run, "segmentation.layers", spec.model["segmentation_layers"]
                )
            validated = validate_run_config(OmegaConf.to_container(run))
            gpus = int(validated.runtime.device.startswith("cuda"))
            if validated.runtime.device == "auto":
                raise ValueError(
                    "Set runtime.device explicitly so the pipeline can reserve resources"
                )
            if gpus:
                run.runtime.device = "cuda:0"
                validated = validate_run_config(OmegaConf.to_container(run))
            step = dict(name=name, gpus=gpus, vram_gb=vram if gpus else 0)
            if spec.track == "A":
                family = shlex.split(download_command(spec.dataset["name"]))[2]
                step.update(
                    command_cwd=str(data_root),
                    command=[
                        "geo-eval-harness",
                        "run",
                        "--config",
                        str(configs / f"{name}.yaml"),
                    ],
                    depends_on=[download_keys[family]],
                )
                for action in cfg["public"].get("cost", []):
                    cost_name = action + "__" + quote(model["name"], safe="")
                    if cost_name not in cost_steps:
                        cost_steps.add(cost_name)
                        steps.append(
                            _cost_step(
                                action,
                                cost_name,
                                step,
                                configs,
                                output,
                                validated,
                            )
                        )
                payload = run
            else:
                step.update(config_dir=str(configs), config_name=name)
                payload = OmegaConf.create(
                    {
                        "mode": "benchmark-eval",
                        "run": run,
                        "dataset": spec.dataset,
                        "splits": spec.splits,
                        "fold": spec.fold,
                        "backend": spec.backend,
                        "native_config": spec.model.get("native_config"),
                    }
                )
            OmegaConf.save(payload, configs / f"{name}.yaml")
            steps.append(step)
            self.outputs[name] = (
                path,
                spec.track,
                spec.backend,
                spec.dataset.get("task"),
            )
        if not self.outputs:
            raise ValueError("Benchmark matrix is empty")
        return OmegaConf.create(
            {
                "pipeline": dict(
                    pipeline,
                    steps=steps,
                    output_base_dir=str(self.root / "pipeline"),
                    on_error=pipeline.get("on_error", "continue"),
                    resume=cfg["resume"],
                    overwrite=cfg["overwrite"] or False,
                )
            }
        )

    def run(self):
        """Execute the planned matrix and return pipeline step statuses after consolidation."""
        from .views import consolidate

        results = PipelineRunner(self.plan()).run()
        completed = [
            self.outputs[r["name"]]
            for r in results
            if r["status"] == "done" and r["name"] in self.outputs
        ]
        consolidate(completed, self.cfg["compare"], self.root)
        return results
