---
sidebar_position: 13.6
title: Benchmark runner
---

# Benchmark runner

Use `mode: run-benchmark` to evaluate geospatial encoders on public datasets or compare models on your own train, validation and test splits. Each model, dataset, seed, backend and optional spatial fold gets its own pipeline step and log.

## Run a public benchmark

From the repository root:

```bash
uv sync --extra benchmark
uv run --extra benchmark pytorch-smt --config-dir conf/examples --config-name benchmark_runner
```

The example downloads m-eurosat and evaluates the RCF preset on CPU. Downloads use the harness CLI and its normal data layout under `benchmark_runner.data_root/data/`. Configure `public.cost: [profile, flops]` to measure each model once using the first public evaluation as the profile dataset. For LoRA, install the `benchmark-lora` extra and configure the harness segmentation adapter settings.

For GPUs, set both the local device for each worker and the physical devices available to the scheduler:

```yaml
mode: run-benchmark
benchmark_runner:
  data_root: /data/geo
  output_base_dir: results/eurosat
  seeds: [0, 1, 2]
  models: [{name: rcf}, {name: timm/resnet34}]
  public: {datasets: [m-eurosat]}
  run:
    input: {bands: rgb, normalization: dataset, image_size: 224}
    runtime: {device: 'cuda:0', batch_size: 32, workers: 4}
  pipeline:
    resources: {gpus: [{id: 0, vram_gb: 24}, {id: 1, vram_gb: 24}]}
    default_vram_gb: 16
    on_error: continue
```

Rerun the same config to resume. Inspect `pipeline/pipeline_state.json` for failed or dependency-skipped steps. Set `overwrite` to a list of step names to repeat selected evaluations. Use a fresh output directory when changing a model, split or protocol.

## Use a trained encoder

Add a model to `benchmark_runner.models`:

```yaml
- name: local_resnet34
  target: pytorch_segmentation_models_trainer.tools.benchmark.SmtBenchModel
  kwargs:
    model_config: /models/unet.yaml
    encoder_checkpoint: /models/best.ckpt
    supported_bands: [red, green, blue]
  segmentation_layers: [layer4, layer3, layer2, layer1]
  native_config: /models/training.yaml
```

Use trusted local Lightning checkpoints. The harness trains its own probe on the encoder representation. The native backend trains the complete architecture and can initialize its encoder from the same checkpoint. For `normalization: model`, set `expected_input_unit`, `pretrain_mean` and `pretrain_std` in the wrapper kwargs.

To inspect the names and output shapes in an encoder, save this as `layers.yaml` beside your training config and run `pytorch-smt --config-dir /models --config-name layers`:

```yaml
mode: benchmark-layers
benchmark_layers: {model_config: /models/unet.yaml, input_shape: [3, 224, 224]}
```

## Private data

Supply `train_dataset`, `val_dataset` and `test_dataset` as Hydra dataset nodes. Alternatively, supply `dataset` and `kfold` to generate train/validation CSVs and keep an independent `test_dataset`. The splitter uses the seed in `kfold` and reuses its CSVs across model seeds. Folds appear in result rows as `dataset__f0`, `dataset__f1`, etc.

```yaml
# Inside benchmark_runner. The dataset nodes referenced below are defined in your training config.
private:
  - name: tiles
    task: segmentation
    num_classes: 6
    bands:
      - {name: red, sensor: planet, wavelength_um: 0.65}
      - {name: green, sensor: planet, wavelength_um: 0.56}
      - {name: blue, sensor: planet, wavelength_um: 0.49}
    backends: [harness, native]
    dataset: ${raw_training_tiles}
    test_dataset: ${independent_test_tiles}
    kfold: {input_csv_path: /data/windows.csv, n_splits: 5, split_strategy: by_image}
```

For the harness, each dataset item must supply a raw image tensor in channel-first order and a class-index mask or classification `label`. Use deterministic preprocessing without Normalize. Band order must match `run.input.bands`. The worker measures per-band statistics on training tiles only. Classification uses the configured KNN or logistic probes. Segmentation selects a probe epoch on validation before evaluating the test split.

For native training, use a complete resolved Lightning config in `native_config`. A model-only YAML also works when the private dataset provides a complete `training_config`. The worker overrides split nodes, seed, device and trainer output directory. The native CSV contains scalar Lightning test metrics and labels its method `native`.

## Compare results

```yaml
# Inside benchmark_runner
compare:
  reference_results: /opt/geo-eval-harness/results/models
  views:
    - {task: segmentation, method: seg-upernet, bands: rgb, normalization: bandspec_zscore, image_size: 224, epochs: 10, datasets: [loveda]}
  aggregations: [avg_rank, elo, improvability]
  tests: [friedman_nemenyi]
```

Use reference CSVs from commit `aa5c12ccc3195c9a2f2b174b509cbc044d298a5d`. Specify the datasets you intend to compare. The output directory contains raw scores and per-dataset confidence intervals in `summary.csv`, aggregated scores in `ranking.csv`, incomplete models in `exclusions.csv` and omnibus tests in `statistics.csv`. Views separate protocols and backends. Select a metric with `metric_name` for native runs. For a custom metric, declare its scale and direction, for example `compare.metrics: {DiceScore: {bounds: [0, 1], direction: max}}`. Seeds are averaged within each dataset before ranking. Friedman needs at least three models and two dataset blocks. A significant result produces a PNG showing mean ranks and the Nemenyi critical difference. For private data, the significance test averages folds within each parent dataset before counting independent dataset blocks.

When publishing results, cite **geo-eval-harness Contributors (2026), geo-eval-harness: A lightweight benchmarking framework for geospatial foundation models**. [Software and citation entry](https://github.com/torchgeo/geo-eval-harness/tree/aa5c12ccc3195c9a2f2b174b509cbc044d298a5d)
