# Adapted from geo-eval-harness, docs/user/segmentation-layers.md at
# aa5c12ccc3195c9a2f2b174b509cbc044d298a5d (https://github.com/torchgeo/geo-eval-harness).
# Copyright (c) 2025-2026 geo-eval-harness Contributors, MIT License.
# See LICENSES/geo-eval-harness-MIT.txt. Modifications Copyright (c) 2026
# Philipe Borba, distributed under GPL-2.0-or-later.
"""Discover stage names and shapes for segmentation.layers."""

import torch
from .bench_model import load_smt_encoder


def inspect_layers(cfg):
    """Print and return tensor output shapes from a CPU probe of benchmark_layers.model_config.

    Args:
        cfg: Root config with ``benchmark_layers.model_config`` and optional
            ``encoder_checkpoint`` and ``input_shape`` (default ``[3, 224, 224]``).

    Returns:
        Mapping from module name to the shape of its tensor output.

    Example YAML:
        mode: benchmark-layers
        benchmark_layers: {model_config: /models/unet.yaml, input_shape: [3, 224, 224]}
    """
    options = cfg.benchmark_layers
    encoder = load_smt_encoder(
        options.model_config, options.get("encoder_checkpoint")
    ).eval()
    shapes = {}

    def record(name):
        def hook(module, inputs, output):
            if isinstance(output, torch.Tensor):
                shapes[name] = tuple(output.shape)

        return hook

    hooks = [
        module.register_forward_hook(record(name))
        for name, module in encoder.named_modules()
        if name
    ]
    try:
        with torch.inference_mode():
            encoder(torch.zeros(1, *options.get("input_shape", [3, 224, 224])))
    finally:
        for hook in hooks:
            hook.remove()
    for name, shape in shapes.items():
        print(name, shape)
    return shapes
