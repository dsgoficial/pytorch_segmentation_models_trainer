"""Hydra schema for mode: run-benchmark."""

from dataclasses import dataclass, field
from typing import Any
from hydra.core.config_store import ConfigStore


@dataclass
class BenchmarkRunnerConfig:
    """Define benchmark axes, shared harness settings, pipeline resources and comparison views.

    Example YAML:
        benchmark_runner: {models: [{name: rcf}], public: {datasets: [m-eurosat]}}
    """

    models: list[dict[str, Any]] = field(default_factory=list)
    seeds: list[int] = field(default_factory=lambda: [0])
    harness_version: str = "0.5.0"
    data_root: str = "."
    output_base_dir: str = "results/benchmark"
    resume: bool = True
    overwrite: Any = None
    pipeline: dict[str, Any] = field(default_factory=dict)
    run: dict[str, Any] = field(default_factory=dict)
    public: dict[str, Any] = field(default_factory=dict)
    private: list[dict[str, Any]] = field(default_factory=list)
    compare: dict[str, Any] = field(default_factory=dict)


ConfigStore.instance().store(
    group="benchmark_runner", name="benchmark_runner_config", node=BenchmarkRunnerConfig
)
