"""Reusable state preserves the existing runners' JSON contracts."""

import json

from pytorch_segmentation_models_trainer.tools.runner_core import RunStateStore


def test_state_round_trip(tmp_path):
    store = RunStateStore(tmp_path / "nested" / "pipeline_state.json")
    state = {"steps": {"eval": {"status": "done"}}}
    store.save(state)
    assert store.load() == json.loads(store.path.read_text()) == state
    assert store.overwrite([1, "2"], int) == {1, 2}
    assert store.overwrite(True, str) is True
    assert store.overwrite(None, str) == set()


def test_command_working_directory(tmp_path):
    from omegaconf import OmegaConf
    from pytorch_segmentation_models_trainer.tools.experiments_runner.pipeline_runner import (
        PipelineRunner,
    )
    import sys

    node = {
        "pipeline": {
            "output_base_dir": str(tmp_path / "state"),
            "steps": [
                {
                    "name": "pwd",
                    "command": [sys.executable, "-c", "import os; print(os.getcwd())"],
                    "command_cwd": str(tmp_path),
                }
            ],
        }
    }
    result = PipelineRunner(OmegaConf.create(node)).run()[0]
    from pathlib import Path

    assert Path(result["log_path"]).read_text().strip() == str(tmp_path.resolve())


def test_pending_multi_gpu():
    from omegaconf import OmegaConf
    from pytorch_segmentation_models_trainer.tools.runner_core.resources import (
        ResourcePool,
    )

    pool = ResourcePool(
        OmegaConf.create({"gpus": [{"id": 0, "vram_gb": 24}, {"id": 1, "vram_gb": 24}]})
    )
    pool.try_reserve({"gpus": 1})
    assert pool.try_reserve({"gpus": 2}) is None
