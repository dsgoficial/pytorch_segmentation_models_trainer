"""Expose the encoder of a Hydra segmentation model to geo-eval-harness."""

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from . import require_harness

require_harness()
from geo_eval_harness.models.interface import BenchModel, InputUnit


def load_smt_encoder(model_config, encoder_checkpoint=None):
    """Instantiate the model YAML and return its encoder with strict checkpoint weights.

    Args:
        model_config: Resolved training YAML or standalone model node.
        encoder_checkpoint: Lightning checkpoint or model state dictionary.
    """
    cfg = OmegaConf.load(model_config)
    node = cfg.get("model", cfg)
    if encoder_checkpoint and "encoder_weights" in node:
        node.encoder_weights = None
    encoder = instantiate(node, _recursive_=False).encoder
    if encoder_checkpoint:
        _restore_encoder(encoder, encoder_checkpoint)
    return encoder


def _restore_encoder(encoder, encoder_checkpoint):
    # SMT Lightning checkpoints include the Hydra DictConfig in hyper_parameters.
    checkpoint = torch.load(encoder_checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    for prefix in ("model.encoder.", "encoder."):
        if any(key.startswith(prefix) for key in state):
            state = {
                key[len(prefix) :]: value
                for key, value in state.items()
                if key.startswith(prefix)
            }
            break
    encoder.load_state_dict(state)


def native_model_with_encoder(model, encoder_checkpoint):
    """Instantiate a native model and initialize its encoder from a trusted local checkpoint."""
    model = instantiate(model, _recursive_=False)
    _restore_encoder(model.encoder, encoder_checkpoint)
    return model


class SmtBenchModel(BenchModel):
    """Benchmark the final pooled stage of an SMP encoder or probe intermediate layers.

    Args:
        bands: Ordered harness BandSpec objects matching supported_bands.
        model_config: YAML containing the SMP model.
        encoder_checkpoint: Optional saved encoder or Lightning state.
        supported_bands: Ordered canonical names used during pretraining.
        expected_input_unit, pretrain_mean, pretrain_std: Model normalization metadata.

    Example YAML (an entry of ``benchmark_runner.models``):
        - name: local_resnet34
          target: pytorch_segmentation_models_trainer.tools.benchmark.SmtBenchModel
          kwargs: {model_config: /models/unet.yaml, encoder_checkpoint: /models/best.ckpt}
          segmentation_layers: [layer4, layer3, layer2, layer1]
    """

    feature_layout = "nchw"

    def __init__(
        self,
        bands,
        *,
        model_config,
        encoder_checkpoint=None,
        supported_bands=("red", "green", "blue"),
        expected_input_unit=None,
        pretrain_mean=None,
        pretrain_std=None,
        **kwargs,
    ):
        if [band.name for band in bands] != list(supported_bands):
            raise ValueError(
                f"Expected bands {supported_bands}, received {[b.name for b in bands]}"
            )
        self.expected_input_unit = (
            InputUnit(expected_input_unit) if expected_input_unit else None
        )
        self.pretrain_mean, self.pretrain_std = pretrain_mean, pretrain_std
        super().__init__(bands=bands, **kwargs)
        self.backbone = load_smt_encoder(
            model_config, encoder_checkpoint
        ).requires_grad_(False)

    def enable_full_finetune(self):
        """Enable backbone gradients when the segmentation protocol requests full finetuning."""
        self.backbone.requires_grad_(True)

    def _forward_patch_features(self, images):
        return self.backbone(images)[-1].mean(dim=(-2, -1))
