# Version 1.6.0 - 2026-12-16

## Bug fixes (GFSS eval feature cache)

- `GFSSModel`: without `gfss.test_feature_cache_dir`, the in-memory eval feature cache now keeps only the current batch's entries (enough for the identity/TTA `rot0` dedupe). It used to hold every batch × every TTA view of full-resolution decoder features for the whole epoch: ~290 GB on the OpenEarthMap test set with `d8`, which got the process OOM-killed. With disk persistence on, behaviour is unchanged.

## Geospatial model benchmarks

- New `mode: run-benchmark` (`tools/benchmark/BenchmarkRunner`): expands models × datasets × seeds × backends × spatial folds into one `PipelineRunner` step each, so GPU scheduling, resume by step name, logs and `on_error` come from the existing pipeline. Public datasets (track A) run the `geo-eval-harness` CLI with its unchanged protocol, so results are comparable to the harness reference CSVs; private datasets (track B) run the new `mode: benchmark-eval`. Schema in `config_definitions/benchmark_runner_config.py`, example in `conf/examples/benchmark_runner.yaml`, guide in `website/docs/user-guide/benchmark_runner.md`.
- `mode: benchmark-eval` evaluates one private split with either the `harness` backend (harness KNN/logistic/segmentation probes on raw tiles, per-band statistics measured on the training fold only) or the `native` backend (full Lightning `train()`, optionally initializing the encoder from a checkpoint). Both write `EvaluationResult` CSV rows.
- `SmtBenchModel` exposes the encoder of any SMP-style pytorch-smt model to the harness (`model.target`), rejecting band orders that differ from the pretraining bands; `mode: benchmark-layers` prints encoder module names and output shapes to fill `segmentation_layers`.
- Consolidation writes `summary.csv` (seed mean/std per protocol), `ranking.csv` (average rank, ELO with bootstrap CI, improvability via `evaluma`), `exclusions.csv` (models missing datasets in a view) and `statistics.csv` (Friedman + Nemenyi critical difference, with a PNG diagram when significant). Seeds are averaged before ranking, and private folds are averaged per parent dataset before the significance test.
- New optional extras `benchmark` (`geo-eval-harness==0.5.0`, `evaluma>=0.3`) and `benchmark-lora`; the harness is imported lazily and its version is checked on entry. Ranking, view selection and layer discovery are adapted from geo-eval-harness (MIT); see `THIRD_PARTY_NOTICES.md` and `LICENSES/`.
- `PipelineStep.command_cwd`: working directory for external command steps (the harness resolves `data/` relative to it).
- `compute_stats(..., include_range=True)` also returns per-channel minima and maxima; accumulation now uses float64.
- The `transformers` extra now requires `peft>=0.21` (needed by the harness LoRA path); `setup.py` now declares `python_requires=">=3.12"`, matching `pyproject.toml`.

## Runner core

- New `tools/runner_core` shared by `ExperimentsRunner` and `PipelineRunner`: `RunStateStore` (state JSON now replaced atomically; `runner_state.json` and `pipeline_state.json` keep their schemas, so in-progress runs still resume), `run_isolated`, `SummaryWriter` and the GPU `ResourcePool` (moved from `pipeline_runner._ResourcePool`, still importable under that name).

## CI

- The `benchmark` job now measures coverage and uploads it to Codecov under a new `benchmark` flag. The benchmark tests are skipped in the `build` job (no `benchmark` extra there), so without this upload `tools/benchmark/` counted as 0% and project coverage dropped.

## Few-shot: pre-extracted `.npz` windows and class mapping in episodes

- New `dataset_loader/npz_window_dataset.py` (`NpzWindowDataset`): image/mask windows stored as one `.npz` per window (arrays `rgb` and `mask`), listed by path in a `mask_path` column. Same output as `MBTilesMaskWindowedDataset` (with `mask_path`/`row_off`/`col_off` metadata), optional `mask_class_mapping` and Albumentations pipeline. Episodes CSVs and the `AefCacheLoader`/`OlmoEarthCacheLoader` keying (`Path(mask_path).stem`) work unchanged, which is what GFSS on OpenEarthMap-style caches needs.
- `tools/few_shot/episodes.py`: `compute_class_fractions` reads `.npz` masks whole and accepts a `class_lut`; `FewShotEpisodesConfig.mask_class_mapping` applies it, so novel-class fractions can be measured in the hierarchy's index space (e.g. two mothers, each split into two children).

## Security: dependency updates for open Dependabot alerts

- `uv.lock`: aiohttp 3.14.5, certifi 2026.10.23, filelock 4.2.12, hydra-core 1.3.8, mako 1.4.3, multidict 7.2.1, pillow 13.0.0, pyasn1 0.6.5, setuptools 84.2.1, urllib3 2.8.0 (yarl 1.25.1 follows multidict). torch is unchanged: the main resolution already has 2.13.0, and the remaining alerts refer to 2.4.1 in the `gpu-ml` fork, which the CUDA 12 RAPIDS stack holds back.
- `web/`: vitest and `@vitest/coverage-v8` to ^4.1.12 and `npm audit fix` of the lockfile; `website/`: `npm audit fix` of the lockfile (no `package.json` change). No `--force` upgrades.
- Pillow 13 compares the crop box with a tuple, so `PolygonRNNInferenceProcessor.crop_and_resize_image_to_bboxes` now passes the numpy box as a tuple (it raised "truth value of an array is ambiguous").
- hydra-core 1.3.8 refuses to instantiate `unittest.mock` targets: `test_build_masks_from_postgis` replaces `PostgisGeoDF` with a plain function instead of a `MagicMock`.

## UNetFormer decoder on smp encoders (`UNetFormerBackbone`)

- New `custom_models/unetformer.py`: UNetFormer decoder (Wang et al., 2022; ported from GeoSeg, GPL-3.0) on any smp encoder, exposing the smp `encoder`/`decoder`/`segmentation_head` interface so context can be injected into the encoder features before decoding. Optional GeoSeg auxiliary head (`use_aux_head`).
- Window padding fix: GeoSeg called `F.pad(x, (0, p), mode="reflect")`, which torch rejects on 4D tensors, and it only worked because the pad never triggers at 256 px. The pad is now a 4-tuple, reflect when possible and replicate when the map is smaller than the window. Inputs of 128-224 px now run (they crashed); at 256 px nothing changes.
- Docs: `website/docs/api/model.md` ("UNetFormer"); example `conf/examples/unetformer_resnet18.yaml`. Tests: `tests/test_unetformer.py` (100% of the module).

## HRNet-OCR of any width and branch-injection hook

- New `build_hrnet_ocr(width=18, n_classes, imagenet_timm=False)` in `custom_models/hrnet_models/seg_hrnet_ocr.py`. It scales the W48 config to branch channels `[w, 2w, 4w, 8w]`, so HRNet-W18-OCR (~12.1M params) is available next to `HRNetOCRW48` (~70M). With `imagenet_timm=True` it copies the timm `hrnet_w{width}` ImageNet weights into every backbone tensor with matching name and shape (`model.loaded_imagenet_keys` reports how many). Needed by the D_Hier architecture-generalisation study, which keeps every model at ~12-15M parameters.
- `HRNetOCR.forward(x, branch_hook=None)`: optional callable applied to the branch tensors entering stage 3. It injects external context into one resolution branch. `None` keeps the previous behaviour bit for bit.
- Docs: `website/docs/api/model.md` ("HRNet-OCR of any width"); example `conf/examples/hrnet_ocr_w18.yaml`. Tests: `tests/test_hrnet_ocr_width.py` (100% of the new code).

## Feature: resume interrupted runs (`resumable: true`)

- New top-level config key `resumable` (default `false`; `TrainConfig.resumable`). When set, `train()` adds a `ModelCheckpoint` that keeps only the latest full training state in `<default_root_dir>/resume_ckpt/<phase>_last.ckpt` (overwritten after every validation), resumes from it with `trainer.fit(ckpt_path=...)` when the run is retried, and deletes `resume_ckpt/` once fit + test complete. Before, a run killed mid-training (e.g. by a GPU-sharing guard) restarted from epoch 0 — up to ~6 h lost per AIO2 seed in the companion project.
- The default logger is pinned to the interrupted run's `lightning_logs/version_N` (read from the checkpoint's `ModelCheckpoint` state): with a new version dir Lightning drops `best_model_score` on restore, and a worse later epoch would overwrite the true best checkpoint used for `trainer.test()`.
- `ExperimentsRunner._clean_output_dir(output_dir, redo=False)` keeps the directory of an interrupted (never completed) run that has resume state; runs forced via `overwrite` or with a changed seed are still wiped. Applies to the seed, k-fold and episodes loops.
- AIO2 (`MeanTeacherModel`, `phase2_trigger: val_best`): `fit_two_phase(model, make_trainer, resume_root=None)` resumes per phase — warm-up from `warmup_last.ckpt`; phase 2 from `correction_last.ckpt`, or from the init checkpoint recorded in `resume_ckpt/aio2_state.json` when it saved no epoch yet — without redoing the warm-up. `make_trainer` now takes `(phase, point)`. ACT mode is not resumed (its slope history is not checkpointed) and writes no resume state.
- A truncated `*_last.ckpt` is reported and ignored instead of crashing the retry. Resumed runs are not bit-identical (DataLoader shuffle state is not restored).
- New module `utils/resume_utils.py`. Docs: `experiments_runner.md` ("Resuming inside a run"), `mean-teacher-aio2.md` ("Resuming an interrupted run"); example line in `conf/examples/mean_teacher_aio2.yaml`. Tests: `tests/test_resume.py` (real CPU fits crashed and resumed; 100% coverage of `resume_utils.py` and `mean_teacher_model.py`).

## Feature: per-tile caches of GEM-15 elevation and Forest Typology 2020 (`tools/aux_rasters`)

- New `tools/aux_rasters/gem15.py`: `download_tile(bounds_wgs84, out_path, size)` reads the [GEM-15](https://developers.google.com/earth-engine/datasets/catalog/projects_climate-and-sustainability_assets_gem-15_v1) surface (DSM: mean, p5, p50, p95, std) and terrain (DTM) models (Google Research, 15 m, CC-BY 4.0) straight from the public COGs in `gs://climate-and-sustainability/gem-15`, resolving the 1x1 degree cell(s) of a tile from the dataset's own static STAC catalog (no Earth Engine account needed), and bilinearly resamples them onto the tile's own WGS84 grid (`.npz` keys `dsm`, `dtm`, `pixel_size_m`; NaN = nodata, which in GEM-15 marks water and low-texture surfaces). `terrain_features(dsm, dtm, pixel_size)` derives 7 relative channels (height above ground `dsm - dtm`, `p95 - dtm`, `dsm_std`, `p95 - p5`, slope from the DTM, topographic position index, validity mask); absolute heights are deliberately not exposed because the dataset reports regional offsets of up to ~5 m against lidar. `Gem15CacheLoader` serves those channels with the same `load_batch(mask_paths, device, size)` interface as `AefCacheLoader`.
- New `tools/aux_rasters/forest_typology.py`: `download_tile(bounds_wgs84, out_path, index, size)` reads the [Forest Typology (ForTy) 2020 v1.0](https://developers.google.com/earth-engine/datasets/catalog/projects_nature-trace_assets_forest_typology_forest_typology_2020_v1_0_collection) probabilities (Google / Nature Trace, 10 m, CC-BY 4.0; primary, naturally regenerating, planted, plantation, tree crops/agroforestry) from the public COGs in `gs://nature-trace/export_rasters/forest_typology_2020_v1_0/` (nearest resampling, uint8 x250, 255 = nodata). The bucket has no spatial index, so `build_index(zones, cache_path)` lists the files of each MGRS grid zone and reads every header once (threaded, cached to JSON; ~10 s for zone 22J's 333 files). `forty_probabilities` adds the sixth class (`OtherLand = 1 - sum`) and `ForTyCacheLoader` serves the 6 channels.
- New `tools/aux_rasters/common.py`: `read_to_tile_grid` (WarpedVRT of one or more source COGs onto a tile grid, later sources only filling nodata; also handles ForTy's south-up files), `tiles_from_manifest` and the threaded, resumable `download_tiles` batch runner with a tqdm bar and a written/skipped/no_data/failed report.
- New CLI commands `download-gem15` and `download-forest-typology` (`--manifest` CSV with `id` + WGS84 bbox columns, `--output-dir`, `--size`, `--max-workers`, `--overwrite`).
- Motivated by the companion doctoral project (D_Hier land-cover segmentation), which has no physical height/relief input among its four sources; built to test terrain and forest-type priors there, not because they were already shown to help.
- Docs: new `website/docs/user-guide/auxiliary-rasters.md`, linked from `aef-embeddings.md`; example `conf/examples/aux_raster_loaders.yaml`. Tests: `tests/test_aux_rasters.py` (offline, synthetic UTM COGs; 100% coverage of the three modules).

## Feature: AIO2 `phase2_trigger: val_best` — start O2C from the warm-up's best-validation checkpoint

- New `MeanTeacherModel` option `phase2_trigger` (`act` default = paper; `val_best`). With `val_best`, `train()` keeps `EarlyStopping` in the warm-up, ACT is not consulted (no `act_warmup_checkpoints/`), and `fit_two_phase` restarts phase 2 from the warm-up `ModelCheckpoint`'s best model. An adaptation for label noise where ACT's curve never appears: in the companion noisy-labels project (multiclass class-swap noise), ACT did not fire in 116 epochs at a constant learning rate — the teacher's training IoU rose smoothly with no plateau-then-acceleration — while validation IoU had peaked at epoch 35. It uses the validation labels, which AIO2's premise assumes unavailable; documented as such.
- New diagnostic `aio2/phase2_started` (both modes) and `aio2/phase2_trigger_val_best`; `aio2/act_triggered` / `aio2/resume_epoch` are reported only in `act` mode.
- Docs: `mean-teacher-aio2.md` gains "Alternative trigger" and a note that ACT needs a constant learning rate (a decaying schedule such as `CosineAnnealingLR` keeps the slope falling, so ACT never fires — observed in the same project, 200 epochs); `conf/examples/mean_teacher_aio2.yaml` shows the option. Tests: `TestValBestTrigger` in `tests/test_aio2_two_phase.py` (scripted validation curve, deterministic early stop and hand-off), unit test in `test_mean_teacher_model.py`.

## Feature: AIO2 two-phase driver — `train()` runs warm-up + O2C correction end to end

- `MeanTeacherModel` (AIO2) previously only ran phase 1: a `mode: train` run stopped once ACT triggered, and phase 2 required a hand-written driver script that did not exist. `train()` now detects `MeanTeacherModel` and runs both phases in one invocation via the new `mean_teacher_model.fit_two_phase(model, make_trainer)`: warm-up with the config's callbacks minus `EarlyStopping` (ACT decides when warm-up ends, not validation patience), then the correction phase from the warm-up checkpoint nearest to `I_r` with `o2c_active=True` and the callbacks unchanged, then `trainer.test()` on phase 2's best checkpoint. Works per seed under `mode: run-experiments` with no extra config.
- New `prepare_phase2_checkpoint(ckpt)`: phase 2 resumes from a copy of the warm-up checkpoint with its `callbacks` state removed. Without this, `Trainer.fit(ckpt_path=...)` restored phase 1's `ModelCheckpoint` best score, so phase 2 had to beat a warm-up score and the model handed to `trainer.test()` could be a pre-correction warm-up checkpoint, i.e. not AIO2's output. Weights (student + EMA teacher), optimizer, scheduler and epoch/step counters are still restored.
- Fix (latent, never ran): ACT's `I_r` is a 1-indexed count of completed epochs, while warm-up files are named by Lightning's 0-indexed `current_epoch` (`epoch_9.ckpt` = state after 10 epochs). Looking up `find_nearest_checkpoint(dir, I_r)` directly could pick a checkpoint one epoch *after* `I_r`; the driver now looks up `I_r - 1`.
- `act_checkpoint_dir` is now optional: when unset, warm-up checkpoints go to `<pl_trainer.default_root_dir>/act_warmup_checkpoints` — per seed under `ExperimentsRunner` (a single fixed directory shared by all seeds would let one seed resume from another seed's warm-up). Previously an unset directory silently skipped all warm-up checkpoints.
- Run diagnostics `aio2/act_triggered`, `aio2/warmup_epochs`, `aio2/resume_epoch`, `aio2/resume_checkpoint_epoch` are written to `callback_metrics` (`stamp_aio2_info`) and kept by the `ExperimentsRunner` seed worker together with the test metrics, so they appear in `_seed_result.json` and `summary.csv`. If ACT never triggers, phase 2 is skipped and `aio2/act_triggered = 0` marks the run as a plain mean-teacher result instead of letting it pass as AIO2.
- Docs: `mean-teacher-aio2.md` "Two-phase orchestration" rewritten for the automatic driver; `pipeline.md` example no longer shows AIO2 as two pipeline steps with a `model.o2c_active=true` override (that override never had an effect — `o2c_active` is a runtime attribute). New `conf/examples/mean_teacher_aio2.yaml` (the docs already referenced it, but it did not exist).
- Tests: `tests/test_aio2_two_phase.py` — real tiny CPU fits through both phases with ACT forced at a known epoch (hand-off epoch, never resuming after `I_r`, phase-2 best checkpoint not from warm-up, no-trigger path, `train()` dispatch, seed-worker diagnostics); `test_mean_teacher_model.py` updated for the `act_checkpoint_dir` fallback.

# Version 1.5.0 - 2026-11-05

## Feature: `TripleGateEnsemble` — fixed-weight ensemble of 3 independently-gated `HiSplit` experts

- New `few_shot/methods/triple_gate_ensemble.py`: `TripleGateEnsemble(expert_a, expert_b, expert_c, aux_name_a="aef", aux_name_b="olmoearth", aux_name_c="tessera")` — the 3-expert extension of `GateEnsemble` (equal `1/3` weight instead of `0.5/0.5`), a separate class rather than generalising `GateEnsemble` to N experts since that class's 2-expert name/interface is already the one cited throughout the companion research project's analysis as "the proposed method". Same `q=` averaging/decode-from-`expert_a`-only/`support_loss`-and-`adapt_to_query`-delegation conventions as `GateEnsemble`, just 3 terms.
- Motivated by the companion doctoral project's investigation (2026-10-28, user request) into whether a third external embedding product (Tessera, see `TesseraCacheLoader` below) beats the 2-source média with statistical significance — built to run the comparison, not because the 3-source combination was already shown to help.

## Feature: `TesseraCacheLoader`, a third drop-in external-embedding source (alongside AlphaEarth Foundations and OlmoEarth)

- New `few_shot/tessera_cache.py`: `download_tile(bounds_wgs84, year, out_path, size, n_bands)` fetches one tile's window from [TESSERA](https://geotessera.org/) (University of Cambridge; 128-dim pixel embeddings from Sentinel-1+Sentinel-2 time series, 10m, global annual coverage 2017-2025, CC0) and saves it as a per-tile `.npz` cache (keys `'tessera'` int8 `(h, w, n_bands)` channel-last — Tessera's own native layout, unlike the other two loaders' channel-first cache — and `'tessera_scale'` float32 `(h, w)`). `TesseraCacheLoader` then reads that cache for `BaseGFSSMethod.wants_aux`/`set_aux` — same constructor/`load_batch` signature as `AefCacheLoader`/`OlmoEarthCacheLoader` (a drop-in third option), returning a channel-first tensor. `dequantize_tessera` implements the product's own per-pixel scale-factor scheme (`v = quantized * scale`, confirmed against the live `geotessera` package's own `dequantize_embedding` and a real downloaded tile) — **not** a fixed linear or sign-sqrt constant like the other two products; `scale` is per-pixel, not a global constant, so it must be downloaded and cached alongside the quantized values, not hardcoded.
- Deliberately bypasses the `geotessera` Python package's own HTTP client at runtime (`open_manifest`/`fetch_cell` use plain `requests.get` with a 120s timeout against `data.source.coop` directly): `geotessera`'s own registry fetch hung indefinitely from the companion research project's environment even though a plain HTTPS GET to the same host completed in ~5-7s (confirmed directly, root cause in the library not identified). Coverage confirmed directly against the live manifest for the companion project's 607 tiles: 606/607 present for 2024 (1 isolated gap, not systemic).
- `open_manifest`/`download_tile` both accept a reusable `manifest`/`cell_cache_dir` (mirrors `OlmoEarthCacheLoader`'s `download_tile(..., root=...)` reuse pattern) — a 0.1x0.1 degree cell is ~130MB and the companion project's 607 tiles need only 308 unique cells, so per-cell caching avoids re-downloading a shared cell once per tile.

## Feature: `ConcatAuxLoader` — fuse 2+ named external embeddings into a single aux input

- New `few_shot/concat_aux_loader.py`: `ConcatAuxLoader(loaders)` concatenates 2+ sub-loaders' embeddings along the channel dim (same `load_batch(mask_paths, device, size)` interface as `AefCacheLoader`/`OlmoEarthCacheLoader`, so it's a drop-in value for any single `gfss.aux_cache_loaders` entry), for a method that wants one gate consuming a fused input instead of `GateEnsemble`'s 2 separate gates averaged after their own `q`. Sub-loaders may be already-built objects, bare cache-directory strings (default `AefCacheLoader`), or Hydra sub-configs with their own `_target_` — resolved by hand, same pattern as `HiSplit._resolve_q_strategy`/`GateEnsemble._resolve_expert`.
- Motivated by the companion doctoral project's "fusão única" ablation (2026-10-26): isolates whether `GateEnsemble`'s "combining AEF+OlmoEarth beats either alone" result is evidence for the late-fusion/separate-gates structure specifically, or just for "more information reaching a single gate" — `q: linear_aef_gate` with `aef_dim: 192` fed by `ConcatAuxLoader([aef_loader, olmoearth_loader])` is the early-fusion baseline that result needs to beat.

## Refactor: `HiSplit`'s `q` dispatch extracted into a strategy pattern; `GFSSModel` auxiliary signals generalised to named, multiple sources

- New `few_shot/methods/q_strategies.py`: the 7 `q` mechanisms (`proto`/`proto_prob`/`linear`/`trans`/`edl`/`logreg`/`linear_aef_gate`), previously dispatched by `if self.q == "..."` branches spread across `setup`/`_scores`/`_q`/`init_from_support`/`support_loss`/`adapt_to_query`, are now one small `QStrategy` subclass each (`ABC` + concrete subclasses, the same shape already used elsewhere in the framework for this kind of dispatch — `ExportInferenceTemplate`/`AbstractConversionStrategy`). `HiSplit(q=...)` accepts a bare string (`_Q_STRATEGIES[q]()` with that strategy's own defaults), an already-constructed `QStrategy` (e.g. `TransStrategy(adapt_iter=10)`), or a Hydra sub-config with its own `_target_` (resolved by hand via `hydra.utils.instantiate`, since `GFSSModel` instantiates `HiSplit` itself with `_recursive_=False`); `HiSplit._resolve_q_strategy` picks the right path once, in `__init__`, and `QStrategy.bind(h)` attaches the owning `HiSplit` afterwards (a strategy cannot take it in its own `__init__` without a circular construction order).
- Each mechanism-specific parameter now lives on the `QStrategy` subclass that actually uses it, not on `HiSplit`'s own constructor: `TransStrategy` owns `adapt_iter`/`lr`/`pi_update_at`/`trans_weights`/`pseudo_label_*`/`tversky_*` (15 params); `EDLStrategy` owns `kl_anneal_steps`/`edl_base_rate`/`base_rate_tau`/`base_rate_smoothing`; `LinearAefGateStrategy` owns `aef_gate_epochs`/`aef_gate_lr`; `ProtoProbStrategy` owns `variance`/`var_floor` (kept as harmless `QStrategy`-base-class defaults too, since `HiSplit.init_from_support`'s shared prototype-variance computation reads them regardless of the active strategy). `HiSplit.__init__` shrinks from ~50 params to ~29: the genuinely cross-cutting ones (`leak`/`widen`/`abstain_measure`/`confidence_weight_measure`/`support_loss_weight_measure`/`hard_decode_measure`/`aef_gate*`/`bcm_teacher_weight`/etc., ~15 orthogonal modifiers that compose freely with almost any of the 7 mechanisms) plus the 4 `logreg_n_*` CV hyperparameters, which look `logreg`-specific but stay shared because `bcm_teacher_weight` (settable with any `q`, not just `logreg`) triggers the exact same `LogisticRegressionCV` fit via `HiSplit._fit_logreg`. Methods used by exactly one strategy but still living on `HiSplit` (`_fit_aef_gate`, `_edl_loss`, `_support_tversky`) now take that strategy's params as explicit arguments instead of reading `self.<attr>`; `_pseudo_label_terms`/`_pseudo_label_threshold` moved wholesale into `TransStrategy` (confirmed via grep to have no other caller).
- `BaseGFSSMethod.__init__(self, **kwargs)` now raises `TypeError` listing any leftover `kwargs` instead of silently discarding them (`super().__init__()` took no arguments, so anything unrecognised by the whole `__init__` chain used to vanish without warning). This is what caught a real regression during the parameter-redistribution above: a stale flat `kl_anneal_steps=...` kwarg aimed at the old `HiSplit` constructor was silently dropped instead of erroring, reverting that test to `EDLStrategy`'s default and changing its outcome. Applies to every `BaseGFSSMethod` subclass (`HiSplit`, `BCM`, `DIaM`, `ClassTrans`, `PrototypeImprinting`, the finetune baselines); surfaced ~20 other previously-silent stale/typo'd config keys across the test suite, all fixed, none changing any other method's real behaviour.
- No externally-visible behaviour change for any valid config: all `HiSplit`-specific and `GFSSModel` integration tests pass (195 in the 2 files most affected, 377 across the full few-shot/GFSS suite), and a live smoke run (`q: linear_aef_gate`, real checkpoint/data) produces bit-identical metrics before/after. `conf/examples/gfss_hisplit.yaml` and the companion research repo's `gfss_method/*.yaml` configs updated to the new nested-strategy syntax where they set a mechanism-specific param.
- `BaseGFSSMethod.wants_aux: bool` + `set_aux(aux: Optional[Tensor])` replaced by `aux_names: Tuple[str, ...] = ()` + `set_aux(aux: Dict[str, Tensor])`: a method now declares which *named* auxiliary signals it wants (e.g. `HiSplit`'s AEF gate declares `("aef",)`) instead of a single boolean, and receives a dict keyed by those names instead of one positional tensor — generalises cleanly to a method composing more than one external embedding (e.g. a future dual-gate method wanting both `"aef"` and `"olmoearth"`) without the ad-hoc `Union[Tensor, Tuple[Tensor, Tensor]]`/`aef_loader2` shape that a first draft of that feature produced (correctly called out in review as the same "just add a parameter" pattern the `q`-dispatch refactor above was fixing).
- `GFSSModel`: `gfss.aef_cache_dir`/`gfss.aef_cache_loader` (singular, unnamed) replaced by `gfss.aux_cache_loaders: Dict[str, <cache-dir string> | <Hydra target>]`, keyed to match a method's `aux_names`; `self.aef_loader` replaced by `self.aux_loaders: Dict[str, Any]`. `_load_aux` now returns `Dict[str, Tensor]` (`{}` instead of `None` when nothing applies), and the TTA-alignment re-augmentation loop (`_predict_logits`) re-augments every entry instead of one tensor. All 5 existing `gfss_method/*aef_gate*.yaml` configs in the companion research repo, and this repo's `conf/examples/gfss_hisplit.yaml`, updated to the new key — no backwards-compatibility shim (internal, pre-1.0 config surface).

## Feature: `GateEnsemble` — fixed-weight ensemble of 2 independently-gated `HiSplit` experts

- Named `DualGateMoE` until 2026-10-28, renamed after a conceptual review (user request): the standard definition of mixture-of-experts requires a gating network producing *input-dependent* weights (conditioned on each example/pixel); a fixed `0.5/0.5` split has no such conditioning, so this is a plain ensemble (probability averaging), not MoE. The companion research project's pilot script *did* test an actual MoE-style mechanism — per-pixel routing weighted by each gate's own split-confidence (`ensemble_splitconf`) — and it lost to this fixed-weight ensemble with strong, consistent significance; calling the adopted method "MoE" was therefore backwards, not just imprecise. `TripleGateMoE` (below) renamed to `TripleGateEnsemble` for the same reason.
- New `few_shot/methods/gate_ensemble.py`: `GateEnsemble(expert_a, expert_b, aux_name_a="aef", aux_name_b="olmoearth")` wraps 2 `HiSplit` instances (each `q: linear_aef_gate`, one per external embedding product) sharing the same frozen base and `K`-shot support; `set_aux` routes the 2 named signals to each expert's own `"aef"` slot, `init_from_support`/`setup` delegate to both, and `forward` averages each expert's own post-gate `q` (via `HiSplit._compute_q`) before a single decode through `expert_a` — `q=` overrides already added to `HiSplit.split_probabilities`/`_decode`/`forward` for exactly this purpose. Equivalent to averaging each expert's full `split_probabilities`, since both share an identical `p_base` (`p_base·avg(q_a, q_b) == avg(p_base·q_a, p_base·q_b)`). Decode-time modifiers (`decoding`/`widen`/`leak`/`sweep`/`abstain_measure`/`confidence_weight_measure`/`hard_decode_measure`) are taken from `expert_a` only; `expert_b` only contributes its own gate-fitted `q`. `support_loss`/`adapt_to_query` delegate to whichever expert is trainable/transductive (averaging the loss when both are), though the only combination exercised by the companion research project and this repo's tests is 2 non-trainable, non-transductive `linear_aef_gate` experts (`pl_trainer.max_steps: 0`).
- First-class library implementation of the companion doctoral project's "média AEF+OlmoEarth" proposed method — the `ensemble_avg` arm of its `run_gate_moe_grid.py` pilot script (plain `0.5/0.5` average of the AEF-gated and OlmoEarth-gated experts' decisions, no per-pixel routing), chosen over that script's `ensemble_splitconf` arm (confidence-routed between the 2 gates) after it beat BCM more consistently across `K`. Runs through the standard `ExperimentsRunner`/`GFSSModel` pipeline (metrics, TTA, checkpoints) instead of only as a one-off script. New `conf/examples/gfss_gate_ensemble.yaml`.
- This required fixing the companion research repo's `experiment_configs/gfss_method/hisplit_*.yaml` configs (`hisplit_trans`/`hisplit_edl`/`hisplit_edl_baserate`/`hisplit_edl_aef_gate`/`hisplit_proto_prob`/the 3 `hisplit_linear_aef_gate*` variants), which had gone stale against the `q`-strategy parameter redistribution above (flat `adapt_iter`/`kl_anneal_steps`/`aef_gate_epochs`/etc. kwargs that no longer exist on `HiSplit`'s own constructor) — confirmed via a CPU smoke run of `run_gate_moe_grid.py` producing bit-identical metrics to before (`aef=0.638 olmo=0.642 ensemble_splitconf=0.640 ensemble_avg=0.639`).
- `website/docs/user-guide/few-shot-segmentation.md` documented `q: linear_aef_gate`/the external-embedding gate mechanism/`aux_names`/`gfss.aux_cache_loaders`/`OlmoEarthCacheLoader`/the nested `q:` Hydra sub-config syntax for a strategy's own params — none of this had ever been documented there since the AEF gate and the `q`-strategy refactor landed in earlier sessions (user-facing docs gap, unrelated to today's `GateEnsemble` work but discovered while adding it).

## Feature: `OlmoEarthCacheLoader`, a drop-in alternative external-embedding source to AlphaEarth Foundations

- New `few_shot/olmoearth_cache.py`: `download_tile(bounds_wgs84, year, out_path, size, n_bands)` fetches one tile's window from [OlmoEarth v1.3 embeddings](https://allenai.org/papers/olmoearth-v1-3) (Allen Institute for AI; 10 m, annualized, 64/128-dim, public S3-compatible Zarr store at `source.coop/olmoearth/olmoearth-v1-3-embeddings`, no auth) and saves it as a per-tile `.npz` cache (key `'olmoearth'`, int8, `-128` nodata), reprojected from the store's own UTM zone grid onto the tile's own WGS84-bounds grid with `rasterio.warp.reproject` (not a naive pixel crop). `OlmoEarthCacheLoader` then reads that cache for `BaseGFSSMethod.wants_aux`/`set_aux` — same constructor/`load_batch` signature as `AefCacheLoader`, so it is a drop-in swap via the new `gfss.aef_cache_loader` Hydra-target config (below), not a new mechanism in `HiSplit` itself. `dequantize_olmoearth` implements the product's own signed-square-root scheme (`v = sign(q)·(|q|/127.5)²`) — **not** `AefCacheLoader`'s linear `/127` scheme, the two products quantize differently.
- New `GFSSModel.__init__` branch: `gfss.aef_cache_loader` (a Hydra target + kwargs), when set, is `instantiate`d instead of the default `AefCacheLoader(gfss.aef_cache_dir)` — any class with a matching `load_batch(mask_paths, device, size)` works, not just `OlmoEarthCacheLoader`. `None` (default) keeps existing `aef_cache_dir`-only configs unchanged.
- New optional dependency group `olmoearth` (`zarr>=3`, `obstore`, `pyproj`) — only needed for `download_tile`; `OlmoEarthCacheLoader` (reading an already-built cache) only needs `numpy`/`torch`, like `AefCacheLoader`.
- Motivated by the doctoral project this was built for, comparing its best AEF-gated method against the same mechanism fed by OlmoEarth v1.3 instead. Coverage (2023-2025 global, 2017-2022 "selected countries" per the dataset's own README) was confirmed directly against the live store, not just the README, for every year the project's tiles actually use in southern Brazil (2017, 2022, 2023, 2025: real embeddings at every one of 19 sampled points; 2016 is out of the store's 2017-2025 range entirely, with no substitute).

## Feature: `HiSplit`'s AEF gate can be composed with any trainable `q` (e.g. `q: edl`)

- New `aef_gate` (`False` by default, no behaviour change): applies the AEF multiplicative gate (`_qfeat`, unchanged) together with `q: linear`, `trans` or `edl`, instead of only through the mutually-exclusive `q: linear_aef_gate`. `aef_gate_linear` (a real `nn.Linear` submodule) is then optimised by the caller's own generic training loop for that `q` (gradients flow through `_scores`, same as `q_weight`/`q_bias`) — **not** `_fit_aef_gate`'s self-contained Adam loop, which stays scoped to `q == "linear_aef_gate"` only; `pl_trainer.max_steps` must therefore be `> 0`, as it already is for any trainable `q`. `aef_gate: true` with a non-trainable, non-`linear_aef_gate` `q` (`proto`, `proto_prob`, `logreg`) raises `ValueError` in `setup` — the gate would never be fit, silently staying at its random initialisation.
- Motivated by the doctoral project this was built for: `q: edl` (the evidential pair head) has its own small, real, checkpoint-independent gain (+0.011 to +0.020 mIoU-novel, consistent in both biomes) that predates the AEF gate and had therefore never been combined with it — the gate was implemented as its own `q` value from the start, making the two mutually exclusive by construction, not because combining them was tried and failed.

## Feature: `HiSplit`'s AEF gate output can be deterministically blended by uncertainty

- New `aef_gate_uncertainty_blend` (`False` by default, no behaviour change), `q: linear_aef_gate` only, an *alternative* to `aef_gate_uncertainty` above (not its composition): instead of giving the base model's `base_vacuity` to the gate's `nn.Linear` as an extra input (where the Adam fit is free to learn around/ignore it), blends the gate's already-computed output deterministically towards `1` (no modulation, raw features) by `1 − base_vacuity` — `gate' = w · gate + (1 − w)`, `w = 1 − base_vacuity` — reusing `_apply_confidence_weight`'s exact blend formula (`w · q + (1 − w) · kept`), applied to the gate's multiplicative factor instead of to `q`. No new learned parameters (`aef_gate_linear`'s input dim stays `aef_dim`, unlike `aef_gate_uncertainty`). Requires `base_output: evidential`.
- Motivated by a direct empirical finding from `aef_gate_uncertainty` (concat) on the doctoral project this was built for: in Pampa, concatenating `base_vacuity` as an input made **no measurable difference** vs. the plain gate (diffs ≈0.0001-0.0015, every Wilcoxon p > 0.1 across all 4 K, both metrics) — consistent with the fit simply learning near-zero weight on that input channel. This deterministic post-gate rule cannot be routed around the same way, since it is not a parameter the fit controls.

## Feature: `HiSplit`'s AEF gate can also consume the base model's own uncertainty

- New `aef_gate_uncertainty` (`False` by default, no behaviour change), `q: linear_aef_gate` only: concatenates the frozen base model's own per-pixel `base_vacuity` as an extra channel to the AEF embedding before the gate's `nn.Linear` — `features' = features * sigmoid(Linear([aef; base_vacuity]))`, `aef_gate_linear`'s input dim becomes `aef_dim + 1`. Requires `base_output: evidential` (`setup` raises `ValueError` otherwise, like `widen: dissonance`). New `HiSplit._base_vacuity`: computes the same quantity `uncertainty()` reports as `base_vacuity`, but directly from `features`/`base_weight`/`base_bias` without going through `q`/`_scores` — `dissonance`/`split_vacuity` need `q` (hence `_qfeat`) to compute and would recurse if used here, so `base_vacuity` is the only uncertainty measure usable inside the gate itself.
- Motivated by a question on the doctoral project this was built for: swapping the gate's frozen checkpoint from R2-normal to R2-EDL already showed a biome-asymmetric effect (helps Pampa, hurts Mata Atlântica — `pesquisa/analise_comparativa_hisplit_estado_da_arte_2026-10-16.md` §8.14 "Gate + checkpoint R2-EDL") purely from which features feed the gate; this instead makes the base model's uncertainty an explicit, learned input the gate itself consumes, to test whether that is a stronger/different signal than only the choice of checkpoint.

## Feature: `HiSplit` can gate its features with an external embedding (AlphaEarth Foundations)

- New `q: linear_aef_gate`: modulates the frozen base features before the linear head — `features' = features * sigmoid(Linear(aef))` — with a per-pixel external embedding (e.g. AlphaEarth Foundations, 64-d, 10 m, phenology-aware) at the base's own feature grid. The gate's `nn.Linear` and the head (`q_weight`/`q_bias`) are fit together by the new `_fit_aef_gate`, a self-contained Adam loop inside `init_from_support` (mirrors `_fit_logreg`'s sklearn fit) — not `pl_trainer`'s generic loop, so `max_steps` stays `0` like `logreg`/`proto`. New `aef_dim`/`aef_gate_epochs`/`aef_gate_lr` (`64`/`200`/`1e-2` by default).
- New `BaseGFSSMethod.wants_aux`/`set_aux(aux)` (default `False`/no-op, every existing method untouched): a method declares it wants an auxiliary per-batch tensor (set as an instance attribute in `setup`), and `GFSSModel` then loads and provides one, re-aligned under every TTA pass with the exact same transform applied to the image (`set_aux` is called once per augmentation, right before that pass's `decode_to`/`decode_variants`, so the auxiliary tensor stays spatially consistent under rotations/flips) — generic enough for any future per-pixel auxiliary signal, not AEF-specific.
- New `pytorch_segmentation_models_trainer.few_shot.aef_cache.AefCacheLoader`: pure I/O, loads a per-tile `.npz` cache (`(n_bands, h, w)` int8, `-128` = nodata) keyed by the integer stem of `mask_path`, resized to the target grid with nearest interpolation; missing tiles fall back to an all-zero (neutral) tensor rather than raising. New `gfss.aef_cache_dir` (`None` by default, disabled) wires it into `GFSSModel`, which only loads anything when the active method's `wants_aux` is `True`.
- Motivated by a 4-stage separability probe run outside this repo (the doctoral project this was built for — `pesquisa/analise_comparativa_hisplit_estado_da_arte_2026-10-16.md` §8.14, Estágios 1-4): plain concatenation of AEF with the frozen base's features gave no linear signal, a generic MLP on the concatenation gave a modest non-linear signal, but this exact multiplicative gate was the strongest and most consistent mechanism of the four, confirmed in 2 biomes (K≥3; K=1 wasn't reliable for any mechanism tested, single-image support). A shallow residual-conv block on the same concatenation was weaker and less stable (overfitting risk already anticipated for a K-shot-sized conv fit) and is not implemented here.

## Feature: `HiSplit` can borrow BCM's hard decision and classifier, gated/weighted by uncertainty

- New `hard_decode_measure`/`hard_decode_threshold` (`None`/`0.3` by default — disabled, no behaviour change): snaps `q` to a one-hot at its own arg-max, per mother, wherever the named uncertainty measure (any key of `uncertainty()`) is below the threshold (confident) — a BCM-style hard override (BCM always overrides; this does it only where the model is confident) instead of HiSplit's usual soft multiplicative factorization, applied in `split_probabilities`/`_decode` right after `confidence_weight_measure`. Motivated by the doctoral project's `hisplit_logreg` result (same `LogisticRegressionCV` classifier as BCM, inside HiSplit's soft decoding): it matched BCM on the Pampa biome but *not* on Mata Atlântica, where BCM still won — meaning the classifier wasn't the whole story, and the hard-vs-soft decision mechanism itself is a candidate explanation worth isolating.
- New `bcm_teacher_weight` (`0.0` by default — disabled, no behaviour change), `trans` only: fits a `LogisticRegressionCV` teacher on the same support as `hisplit_logreg`/BCM (via the existing `_fit_logreg`, now triggered by this weight too, independent of `q`) and adds a cross-entropy of `q` against that teacher's arg-max on the query, weighted by the teacher's own confidence (`1 − entropy`) — distils BCM's decision into `q` through training instead of adopting BCM's hard-override mechanism wholesale at decode time.

## Feature: `HiSplit`'s `trans` adaptation can add a Tversky term on the support

- New `tversky_weight`/`tversky_alpha`/`tversky_beta` (`0.0`/`0.5`/`0.5` by default — disabled, and the Dice coefficient if enabled with defaults), only meaningful for `q: trans`: adds `tversky_weight * (1 − mean_c Tversky_c)` to `adapt_to_query`'s per-map SGD loss, computed from the same `q`/support targets as the existing `_support_ce`, but as a soft TP/FP/FN Tversky index averaged uniformly over children *present* in that episode's support (absent children are excluded, not scored as a spurious perfect match) instead of `_support_ce`'s per-pixel average. Motivated by investigating (on the user's request) whether `_support_ce`'s per-pixel averaging — which, on a tiny and possibly imbalanced K-shot support, lets the easier/majority child dominate the gradient — could be part of why the confidence-gated pseudo-label mechanisms above never once saw a confidently-predicted novel pixel across 120 pilot runs. `tversky_beta > tversky_alpha` penalises missing a child (false negative) more than over-predicting it, which can be used to push confidence specifically onto an under-predicted `novel` child; `tversky_alpha == tversky_beta == 0.5` reduces to the Dice coefficient.

## Feature: `HiSplit`'s pseudo-label self-training can use a periodic-snapshot teacher instead of the live `q`

- New `pseudo_label_teacher_period` (`0` by default, no behaviour change), only meaningful together with `pseudo_label_weight`/`pseudo_label_contrast_weight` above: every `pseudo_label_teacher_period` `adapt_to_query` iterations, the current `(weight, bias)` are frozen (`.detach().clone()`) as a "teacher"; until the next snapshot, the confidence gate and the pseudo-label itself (`_pseudo_label_terms`' new `q_teacher` argument) are computed from that frozen teacher's `q` under `torch.no_grad()`, while the live, differentiable student `q` still supplies the CE probability actually being optimised towards the teacher-chosen pseudo-label. `0` (default) keeps the exact prior behaviour (the live `q` is its own teacher). Motivated by prior investigation into student-teacher/Mean-Teacher-style semi-supervised training: a *continuously* updated (e.g. EMA) teacher risks the teacher-student weight coupling failure mode documented in "Switching Temporary Teachers" (NeurIPS 2023) — periodic discrete snapshots, as used here, were chosen instead to decouple the pseudo-label source from the gradient being optimised without that risk. EDL/evidential uncertainty was investigated as a way to drive the teacher snapshot or the confidence gate itself and found not worth implementing for this mechanism (no CHANGELOG entry, no code change — the investigation didn't pan out).

## Feature: `HiSplit` (`q: trans`) can self-train on confidence-gated pseudo-labels from the query

- New `pseudo_label_weight`/`pseudo_label_contrast_weight` (both `0.0` by default, no behaviour change), only meaningful for `q: trans`: every `adapt_to_query` SGD iteration, pixels in the superclass whose split entropy is below `pseudo_label_threshold` (optionally curriculum-scheduled from `pseudo_label_threshold_start`, rising over `adapt_iter`) get their own (stop-gradient) arg-max as a pseudo-label. `pseudo_label_weight` adds a CE of `q` against that pseudo-label, weighted by `1 - entropy`; `pseudo_label_contrast_weight` adds a hinge repulsion (`relu(cos(P_kept, P_novel) - pseudo_label_contrast_margin)`, the same formula `RefinementAwareWrapper`'s sub-prototypes use) between the mean features of the pixels pseudo-labelled as the mother's kept child vs. any novel child, skipped per map below `pseudo_label_min_pixels` confident pixels on either side. Motivated by two negative results on the doctoral project this was built for: `support_loss_weight_measure` had no signal on the tiny K-shot support set, and an unsupervised sub-prototype clustering (`RefinementAwareWrapper`, measured via `separability_probe.alignment_csv`) didn't align with the target split any better than plain k-means — this instead self-trains on the query, where there are enough pixels, using the model's own confident predictions as a substitute for the missing labels contrastive-learning baselines need.

## Feature: `HiSplit`'s training loss can be reweighted by evidence/uncertainty

- New `support_loss_weight_measure` (`None` by default, no behaviour change): a key of `uncertainty()` (e.g. `base_vacuity`/`dissonance` on an evidential base, or `split_vacuity` with `q: edl`) reweights every pixel's contribution to `q`'s training loss (`linear`/`trans`'s CE in `_support_ce`, `edl`'s MSE+KL in `_edl_loss`) by `1 - measure(x)`, computed once per `support_loss` call on the same support features — pixels where the base model's own evidence is weak count less. Complements `confidence_weight_measure` (which reweights the *decoded split* at inference) by instead reweighting *training*; the two are independent and can be combined.

## Feature: `HiSplit.confidence_weight_measure` can be compressed before blending

- New `confidence_weight_power`/`confidence_weight_scale` (both `1.0` by default, no behaviour change): the measure named by `confidence_weight_measure` is now transformed as `clamp(scale * measure ** power, 0, 1)` before computing the blend weight `w = 1 - measure`. Motivated by a real case: `dissonance`'s measured distribution on a trained checkpoint (mean ≈0.41, not saturated near either endpoint — see `tile_mean`/`coverage@` already logged by `GFSSUncertaintyMetrics`) gives `w ≈ 0.59` on average, pulling every pixel ~41% of the way towards the mother's kept child regardless of the few-shot classifier's own confidence, enough to collapse the novel class entirely at K≥3-5 in both biomes. `confidence_weight_power=2.0` (optionally combined with `confidence_weight_scale`) compresses a mid-range measure like this towards 0, reducing how disruptive the gate is, without touching measures whose own range is already informative (e.g. `split_vacuity`, observed mean ≈0.012).

## Bug fix: BCM / HiSplit-logreg's parallel CV grid search was slower than sequential in production

- The `n_jobs` parallelization below (added the same day) made production runs *slower* (~350s/run measured, worse than the ~210s/run sequential baseline) despite a clean ~2x speedup in an isolated single-user benchmark. Cause: OpenBLAS defaults to one thread *per core* in every process, `loky` workers included — `n_jobs` workers each then spawning a full machine's worth of BLAS threads oversubscribes the box (confirmed: `threadpoolctl.threadpool_info()` showed 32 OpenBLAS/OpenMP threads per process on this 32-core machine, with `uptime` load average already ~20 from other users' jobs). Every fit (grid search and the final one) now runs under `threadpoolctl.threadpool_limits(limits=1)`, making `n_jobs` the only level of parallelism, as sklearn's own internal CV parallelism does. Re-measured under real concurrent load: `n_jobs=4` beat 1/8/16 (~1.5x over sequential); `n_jobs` in `bcm.yaml`/`hisplit_logreg.yaml` lowered from 8 to 4 accordingly.

## Performance: BCM / HiSplit-logreg's CV grid search runs in parallel

- `BCM`/`HiSplit(q="logreg")` fit a `LogisticRegression` per (CV fold, C) grid point — 5 folds x 10 Cs = 50 independent fits per mapped base class, sequential, on every pixel of the support (unaffected by the backbone-caching fixes above: the cost here is `sklearn`'s CPU-bound fit, not the GPU backbone). New `BCM(n_jobs=1)` / `HiSplit(logreg_n_jobs=1)` parallelize those 50 fits via `joblib` (`loky` backend); default `1` is sequential, byte-for-byte the same as before this option existed (the per-fold class balancing, which consumes the shared RNG, still runs sequentially in the original order *before* any parallel fit starts, so the RNG's state — and hence every result — is independent of `n_jobs`; verified with a same-seed parity test). See the bug fix above for the BLAS-oversubscription pitfall this ran into in production and the `threadpool_limits` fix. Not `-1` (all cores) by design — the pilot already runs 2 configs concurrently (GPU bin-packing) on a server shared with other users.

## Bug fix: eval feature cache could corrupt fine-tuning-baseline metrics

- `GFSSModel._feature_cache_path`: `gfss.test_feature_cache_dir` (added the same day, see below) persisted `self.model.features` keyed only by (checkpoint, dataset CSV, TTA augmentations, batch size) — correct for every frozen-backbone method, but for the fine-tuning baselines (`gfss.backbone.trainable != none`, `base_reference is not None`) `self.model` is fine-tuned *during that specific run*, on that run's own support episode, so a different run sharing the same checkpoint+csv+augmentations key would have genuinely different features. Caught before any fine-tuning run actually used the cache (the pilot wired `test_feature_cache_dir` in only after the baselines had already completed under the un-cached code). Disk persistence is now skipped whenever the backbone is trainable; the in-process (non-persisted) dedup from the same change stays safe either way, since the model doesn't change within one test epoch.

## Performance: GFSS eval-time backbone passes deduplicated and optionally cached across runs

- `GFSSModel._predict_logits`/`_eval_step`: the frozen backbone was run on the query set's "identity" (non-augmented) view twice per batch — once directly in `_eval_step` (for uncertainty/transductive adaptation) and again as TTA's own `rot0` iteration — now the second reuses the first's result. `__base__`'s logits also recomputed `features(x)` from scratch via `ref.base_logits(x)` even when the backbone is frozen (`base_reference is None`, every method except the fine-tuning baselines), where `ref is self.model` makes that the exact same computation as the `feats` already in hand; now reused directly. With TTA (`tta_mode: d8`, 8 augmentations), this cuts the backbone passes per eval batch from 17 (1 + 8 + 8) to 8.
- New `gfss.test_feature_cache_dir` (`None` by default — no behaviour change unless set): persists the eval-time backbone features to disk, keyed by a hash of (base checkpoint, `test_dataset`/`val_dataset` CSV, TTA augmentations, batch size). A K-sweep's 60 runs (shots x draws x seeds) that share a seed and biome evaluate the *same* frozen backbone on the *same* query tiles under the *same* TTA — each run is its own subprocess (`ExperimentsRunner._run_single`), so only disk persistence (not just the in-process dedup above) lets run 2..N of a seed skip the backbone pass on the query set entirely, loading the first run's cached features instead. Verified bit-identical metrics between a cached and an uncached run. Example in `conf/examples/gfss_base_only.yaml`.

## Bug fix: ExperimentsRunner ignored a widened `seeds` list on resume

- `_run_seed_loop`/`_run_kfold_loop`/`_run_episodes_loop`: on resume, `all_seeds` was always read from the stored `runner_state.json`, even when `experiments_runner.seeds` had been explicitly widened since (e.g. `[42]` → `[42, 123, 456, 789, 1024]` to add seeds for statistical power). The new seeds were silently never run — every resumed invocation kept iterating only the old, narrower stored list forever, with the step reporting `done` the whole time. Auto-generated seeds (`seeds` omitted, `n_runs` used) still reuse the stored list as before — they're random, so that's the only way to keep them stable across resumes. New `_resolve_all_seeds` helper picks the current explicit `seeds` over the stored list when one is given; the per-position staleness checks (already comparing `shots`/`draw`/`fold_idx`) now also compare `seed`, so a changed seed order/removal (not just an append) is recomputed instead of silently mismatched.

## Performance: PipelineRunner preflight runs config checks concurrently

- `PipelineRunner._preflight`: validated every step's config with one blocking `subprocess.run(... mode=validate-config)` after another — each cold-starts a fresh `pytorch-smt` process (importing torch/lightning/hydra alone takes several seconds), so a ~100-step pipeline spent several minutes on preflight alone before the first real step could start, every time the pipeline was (re)launched. The wait is on a child process, not CPU-bound Python, so it now runs on a bounded `ThreadPoolExecutor` (8 workers) instead of sequentially; failures are still reported in step order (not completion order) so the error message stays reproducible.

## Performance: GFSS adaptation no longer re-runs the frozen backbone every training step

- `GFSSModel.training_step`: for every method with a frozen backbone (`gfss.backbone.trainable: none`, the default — all `HiSplit` variants, `BCM`, prototype-based methods, etc.), each of the `pl_trainer.max_steps` optimizer steps re-ran the full base backbone forward pass (ResNet/UPerNet) plus the raster read on whatever mini-batch the train `DataLoader` yielded, even though the support set has no random augmentation (`Normalize` + `ToTensorV2` only) and `_get_support()` already caches those exact features for `init_from_support`. With small supports (`K` ≤ 20) looped over `max_steps: 100-200` times, this meant hundreds of redundant backbone passes per run and was the dominant cost of `q: linear/trans/edl/leak` (CPU/IO-bound, not GPU-bound — confirmed via 0% sustained GPU utilization during training). `train_dataloader` now serves batches straight from `_get_support()`'s cached tensors (same `batch_size`/`shuffle`/`sampler`/`drop_last` schedule) and `training_step` consumes them directly, skipping `_features_and_masks` entirely, whenever the backbone is frozen and the method doesn't need a raw-image KD snapshot (`requires_snapshot`, only ever true together with a trainable backbone). The fine-tuning baselines (`backbone.trainable != none`) are unaffected — they still need gradients through the backbone on raw images every step.

## Bug fixes

- `BCM` (`sampling: us`): `_balance` crashed with `ValueError: zero-size array to reduction operation minimum which has no identity` when a `StratifiedKFold` training split had zero novel-class pixels — possible with very small supports (`K=1`). Now a no-op (nothing to undersample) instead of raising.
- `BCM`'s `_LogisticRegressionCV`: fixing the above surfaced a second, related crash — a fold whose training split ends up single-class (one novel-class pixel can land entirely in the held-out test portion with few positives) made `LogisticRegression.fit` raise `ValueError: ... needs samples of at least 2 classes`. That fold's scores are now left at 0 (skipped) instead of raising.
- `BCM`'s `_LogisticRegressionCV`: fixing the above two surfaced a third, deeper crash with the same message — not a CV fold this time, but the full (non-split) support itself: a `K=1` support tile can be entirely covered by the novel class (`mask_class_mapping` only remaps base classes to "not novel", so a crop with no base-class area at all has zero negative pixels anywhere), so the final `LogisticRegression.fit(X_b, y_b)` outside the CV loop raised. `fit()` now detects a single-class `y` upfront and leaves `self.clf = None`; `predict_proba` returns probability 1.0 for that one class instead of calling the (nonexistent) classifier.
- `ExperimentsRunner._run_episodes_loop`/`_run_kfold_loop`: resuming matched a stored result to the current request by `run_idx` **position** alone, never checking that the stored `shots`/`draw` (episodes) or `fold_idx` (k-fold) at that position was actually what's being requested now. Widening `experiments_runner.episodes.shots` (e.g. `[1, 5]` → `[1, 3, 5]`) shifts every position from the insertion point on — the old `run_idx=2` meant `shots=5`, the new one means `shots=3` — so the newly-inserted value was silently skipped as "already done" while the shifted value was silently duplicated under the wrong `run_idx`, and the true new value never ran. Same issue in k-fold when `n_splits` changes with more than one seed (the per-seed `run_idx` stride changes). Both loops now compare the stored `shots`/`draw`/`fold_idx` against the current request at that position and recompute (not skip) on any mismatch, logging why.

## GFSS: uncertainty-gated abstention in HiSplit

- `HiSplit(abstain_measure, abstain_threshold)`: wires the existing `abstention()` map into decoding — pixels it flags (base model predicts a mother whose split uncertainty, any key of `uncertainty()`, exceeds the threshold) get their novel children's logits forced to `-inf`, falling back to the mother's kept child. Independent of `widen`/`sweep`, requires `decoding: hierarchical`. `None` (default) keeps the previous behaviour unchanged. Example `conf/examples/gfss_hisplit.yaml`.
- `HiSplit(confidence_weight_measure)`: a continuous alternative to `abstain_measure`'s hard cutoff — every pixel's `q` is blended towards the mother's kept child by `1 − measure(x)` instead of an all-or-nothing threshold, so every pixel's confidence modulates the split instead of only the ones that cross a cliff. Applies to every consumer of `q` (`split_probabilities` and hierarchical decoding), so unlike `abstain_measure`/`widen` it also works with `decoding: flat`. Composes with `abstain_measure`/`widen` (applied before them). `None` (default) keeps the previous behaviour unchanged.

## Separability probe

- `separability_probe.alignment_csv` (optional, `alignment_scores`): label-free alignment diagnostic on the probe's test pixels. Per base seed, it gives NMI and purity between the pair labels and (i) the argmax-cosine sub-prototype assignment of a `RefinementAwareWrapper` (R2-C) and (ii) k-means on the L2-normalized features (a reference for any base model). It also gives each sub-prototype's pixel share and positive-class fraction. It shows whether the unsupervised split of the merged superclass follows the pair before anyone tunes the sub-prototype repulsion. `alignment_kmeans_clusters` defaults to the number of sub-prototypes, else 4. Off by default, so the probe CSV is unchanged.
- `mode: separability-probe` (`tools/few_shot/separability_probe.py`, `SeparabilityProbeConfig`): per base seed × support episode, fits a logistic-regression and a class-mean cosine probe on the frozen decoder features of two classes (support, full labels) and writes AUROC / balanced accuracy / AP on the test windows. Example `conf/examples/separability_probe.yaml`.

## Refinement-aware base training

- `custom_models.refinement_aware.RefinementAwareWrapper`: wraps an smp model and adds label-free auxiliary losses on the decoder features for category splitting — Canny edge prediction (kornia, `edge_region: all | superclass`) and superclass sub-prototypes (sharp, balanced, separated assignments). `canny_targets` helper. Example `conf/examples/refinement_aware_base.yaml`.
- `Model`: models exposing `compute_auxiliary_losses(masks)` get those terms added to the loss and logged (`losses/<stage>_<name>`).
- `FrozenLinearHeadSegmenter`: unwraps models exposing `gfss_unwrap()`.

## GFSS: boundary metrics

- `GFSSMetrics(boundary_width=w)` / `gfss.boundary_width`: IoU per class and mIoU (all/base/novel) restricted to the trimap band within `w` px of ground-truth label changes (`boundary/...` keys); `few_shot.metrics.boundary_band` helper. Default 0 (off).

## GFSS: comparisons with BCM and H²EDL

- `BCM(ensemble=True, ensemble_full_weight=5)`: shot-wise ensemble of the paper (one model per support tile + the all-tiles model); with `beta: 0.5` reproduces the paper setting. Parity test against the official code with ensemble and Tukey (`bcm_ensemble_reference.pt`).
- `HiSplit`: `q: logreg` (BCM's cross-validated logistic regression on the HiSplit support targets), `feature_power` (Tukey's power on the features used by q), `negatives: superclass | all` (where "not novel" support pixels become negatives of the split) and `edl_base_rate: inverse_frequency` for `q: edl` (H²EDL-style base rate from the support targets). Defaults unchanged.

## GFSS: BCM baseline

- `few_shot/methods/bcm.BCM`: port of the official BCM classifier (Sakai et al., NeurIPS 2024; github.com/IBM/BCM) — base→novel mapping mined by co-occurrence (`mapping: mined`, official) or taken from the hierarchy (`mapping: hierarchy`), one cross-validated logistic regression per mapped base class on the frozen features with class balancing, base prediction overwritten only where it is the mapped class. Parity test against tensors produced by the official code (`tests/testing_data/few_shot/bcm_reference.pt`). Example `conf/examples/gfss_bcm.yaml`.
- `BaseGFSSMethod.decode_to(features, size, upsample)`: output-resolution logits (default: upsample the feature-resolution logits); `GFSSModel` uses it, so methods that decide after upsampling several maps (BCM) reproduce the official rule.

## GFSS: test-time augmentation

- `GFSSModel` applies the base `Model`'s TTA options (`tta_mode: d8|d4|flip`, `use_tta`) at test time: method logits, decoding variants and the reference base model are averaged over the de-augmented views (`apply_tta`), so GFSS results are comparable with base models evaluated with TTA. Transductive methods adapt once on the original view; uncertainty maps use the original view.

## GFSS: diversity- and uncertainty-driven support selection

- `build-fewshot-episodes` gains an optional `selection` block (`FewShotEpisodesConfig.selection`): with a frozen base model (`model`, `base_checkpoint` path or `from_runner` + `seed`) and an image `dataset` over the same windows, computes label-free tile descriptors — decoder embedding pooled over the predicted superclass (or the whole tile) and base uncertainty (`base_entropy`; `base_vacuity`, `base_dissonance` for an evidential base) — and selects supports by `method: kcenter` (greedy farthest point, random first window per draw, nested across K, optionally weighted by `uncertainty ** gamma`) or keeps `random` while measuring. New columns `selection`, `diversity` (Vendi score) and `uncertainty`.
- New `tools/few_shot/support_selection.py`: `weighted_kcenter`, `support_diversity` (reuses `tools/coreset/vendi_score`) and `tile_descriptors`.
- ExperimentsRunner: these columns are not copied to the per-episode support CSVs.

## Bug fixes (EDL test-time metrics)

- `Model._prepare_preds_for_metrics`: an EDL model (`EvidentialWrapper`) returns a dict (`logits`, `evidence`, `alpha`, `probs`, `uncertainty`) instead of a tensor. `_shared_step` already unwrapped this dict to `probs` for train/val metrics, but `test_step` and `_test_step_sliding_window` called `_prepare_preds_for_metrics` directly on the raw dict, which only accepts tensors — so `MulticlassJaccardIndex/test` and friends were silently skipped for every EDL run (only `loss/test` survived), with or without TTA (`apply_tta` also returns a dict for dict-valued models). `_prepare_preds_for_metrics` now unwraps a dict's `"probs"` key first, fixing both callers from one place.
- Tests: `tests/test_model_training_step.py` (`_prepare_preds_for_metrics` unwraps a dict with `probs`, still returns `None` for a dict without it) and `tests/test_edl_training_smoke.py::TestEDLTestStep` (`test_step` logs `MulticlassJaccardIndex/test` for an EDL model, with and without `tta_mode`).

## Bug fixes (per-class IoU missing at test time)

- `Model.test_step` and `_test_step_sliding_window`/`on_test_epoch_end`: per-class IoU (`self._per_class_iou`, enabled whenever `cfg.class_definitions` is present) was only ever logged from `_shared_step`, which `training_step`/`validation_step` call but `test_step` does not — so every test run only ever got the aggregate `MulticlassJaccardIndex/test`, never `val_iou/<class>`-style per-class breakdown, with no equivalent `test_iou/<class>` existing at all. Both test paths now log `test_iou/<class>` (sliding-window mode accumulates with `.update()` per image and computes/logs/resets at `on_test_epoch_end`, matching the existing `test_metrics` pattern). Guarded with `getattr(self, "_per_class_iou", None)` so `inference_mode=True` instances (which skip the whole metrics block in `__init__`) are unaffected.
- Tests: `tests/test_model_training_step.py::TestTestStepPerClassIoU` (logs `test_iou/<class>` when `class_definitions` is configured, logs nothing extra otherwise) and `tests/test_model_sliding_window.py` (`_per_class_iou.update()` called once per image in `_test_step_sliding_window`, `on_test_epoch_end` computes/logs/resets it, no-ops cleanly when absent).

## GFSS: fine-tuning baselines

- `few_shot/methods/finetune.FineTune`: linear head over all classes with base rows from the checkpoint and novel rows initialised from the mother (or the scaled prototype); trains only the superclass children (`train_rows: children`, B1a isolated fine-tuning), the novel rows or the whole head, with the DIaM-projected support CE (S-novel labels) and optional hierarchical KD (`kd_weight`) to the frozen base model.
- `gfss.backbone.trainable: none | decoder | all | lora` (`GFSSConfig.backbone`): `FrozenLinearHeadSegmenter.enable_training` unfreezes the decoder or encoder+decoder with the framework's `freeze_modules_by_name`, or injects LoRA adapters in place into the encoder (`peft.inject_adapter_in_model`); BatchNorm and the 1x1 head stay frozen. `GFSSModel` keeps a frozen copy of the base model as reference (KD snapshot via `support_loss(..., snapshot_logits=...)`, base predictions for `locality`) and optimises method + unfrozen backbone parameters.
- Docs: how these baselines differ from the framework's `fine_tuning` strategies (`few-shot-segmentation.md`).

## GFSS: LDAM class counts and prototype options

- New `mode: count-class-pixels` (`tools/few_shot/class_counts.py`, `ClassCountsConfig`): pixel count of each class over a window index after an optional class remapping, written as JSON. Example `conf/examples/count_class_pixels.yaml`.
- `ClassTrans(base_class_counts=...)`: base-class counts from the training set (list or the JSON above, read lazily at `init_from_support` so it may be produced by an earlier pipeline step) + novel counts from the support for the LDAM margins, as described in the paper; `class_counts` keeps precedence; default unchanged (support only).
- `PrototypeImprinting`: `scale: mother_norm` and `bias: zero | base_mean | mother` (default unchanged: `base_norm`, `zero`).

## GFSS: abstention and calibration of the uncertainty

- `GFSSUncertaintyMetrics`: abstention operating points `coverage@<t>/<map>` and `risk@<t>/<map>` (`abstain_thresholds`) and `ece/<map>` (calibration of `1 − u` against the correctness of the split decisions, `ece_bins` grouped from the fine histogram). Configurable via the new `gfss.uncertainty_eval` node (`GFSSConfig.uncertainty_eval`).
- `HiSplit.abstention(features, measure, threshold)`: abstention map (pixels of a mother whose split uncertainty exceeds the threshold go back to the mother class).

## GFSS: boundary of the superclass (P2)

- `HiSplit`: `leak` (hierarchical leak "HierTrans": learned `t[n, c]` moves mass from other base classes into each novel child, trained with the NLL of the final distribution on the support; hierarchical decoding lets the superclass absorb the leaked mass, and a pixel outside the superclass either keeps the base class or becomes a child — classes outside the superclass are compared with a common per-pixel shift, so uneven leak fractions never swap neighbours), `widen: prob | dissonance` + `widen_threshold` (novel child where the mother is the base's second choice above a probability or dissonance threshold and q prefers the novel child), `novel_prior_weight`, and `sweep` (thresholds evaluated as extra decoding variants).
- `BaseGFSSMethod.variant_names()` / `decode_variants()`; `GFSSModel` evaluates each variant with its own `GFSSMetrics` (`test/var/<name>/...`, `val/var/<name>/...`).
- `ClassTrans(hierarchical_mask=True)`: ablation where the transition into a novel class only comes from its mother's column.
- Tests: `tests/test_gfss_model.py` base checkpoint fixture is module-scoped (one ~45 MB file per module instead of one per test).

## GFSS: evidential HiSplit and uncertainty evaluation

- `HiSplit(q="edl")`: evidential pair head (Dirichlet over the children of each mother, `q = α/S`) trained on the support with the EDL MSE loss plus the KL regulariser annealed over `kl_anneal_steps`.
- Evidential base models: `FrozenLinearHeadSegmenter` unwraps an `EvidentialWrapper` (`evidential` flag); `BaseGFSSMethod.setup(..., base_output="softmax"|"evidential")` with `base_alpha`/`base_probabilities`; `GFSSModel` passes it. HiSplit splits the mother's evidence and base rate by `q` (`α_child = α_mother·q`, exact Dirichlet aggregation).
- `BaseGFSSMethod.uncertainty_names()` / `HiSplit.uncertainty()`: per-pixel `split_entropy`, `split_vacuity` (edl), `base_vacuity` and `dissonance` (evidential base).
- New `few_shot/uncertainty.py`: `vacuity`, `dissonance` (Jøsang), `normalized_entropy` and `GFSSUncertaintyMetrics` (binned AURC of the split decisions; per-tile mean uncertainty and Spearman correlation with the tile error). `GFSSModel` evaluates and logs them as `test/unc/...` / `val/unc/...` when the method provides uncertainty maps.

## Bug fixes (GFSS / ExperimentsRunner)

- `build-fewshot-episodes` and `GFSSModel` (`gfss.base_checkpoint`): interpolations to the root config (e.g. `${paths.masks_dir}`, `${paths.outputs_dir}/r2_pampa`) failed with `InterpolationKeyError` because the node was merged into its dataclass detached from the root; it is now resolved first.
- ExperimentsRunner `summary.csv`: mean/std rows crashed (`'float' object has no attribute 'numerator'` in `statistics.stdev`, Python 3.13) when a metric was `nan` in some run (e.g. per-class IoU of a class absent from the test set). `nan` values are now skipped in the aggregates.

## GFSS: HiSplit (hierarchical split of a base class)

- `few_shot/methods/hisplit.HiSplit`: `p(child) = p_base(mother) · q(child|x)` over the frozen base, other classes unchanged; `q` variants `proto` (cosine to support prototypes), `proto_prob` (diagonal Gaussian, shared or per-class variance), `linear` (trained on the support in `trainer.fit`) and `trans` (linear + per-tile transductive entropy/prior restricted to the superclass). S-novel "free negatives" (not-novel pixels the base predicts as the mother), several mothers, hierarchical decoding that preserves base predictions outside the superclass, or flat decoding. Example `conf/examples/gfss_hisplit.yaml`; documented in `user-guide/few-shot-segmentation.md`.

## GFSS methods: prototype imprinting, DIaM, ClassTrans

- `few_shot/losses.py`: shared GFSS losses — `projected_ce` (DIaM's π_S: "not novel" pixels use the sum of base probabilities, weighted like the official `compute_wce`), `entropy_and_marginal_kl`, `hierarchical_kd` (π_new2old into each mother), `class_prior`, `novel_prototypes`, `support_one_hot`, `default_not_novel_weight`.
- `few_shot/methods/prototype.PrototypeImprinting`: training-free baseline; novel rows = normalised support prototypes × `scale` (`base_norm`, `unit`, number).
- `few_shot/methods/diam.DIaM`: port of the official DIaM classifier (transductive; one classifier per query tile; weights/iterations/lr/π schedule as in the official config), generalised from background to mother classes.
- `few_shot/methods/classtrans.ClassTrans`: port of the official ClassTrans `TransitionClassifier`, faithful to the code (optimal-transport init, transition branch on base logits with zero-initialised `layer_scale`, 4-term loss with KD, LDAM from iteration 101), without the OpenEarthMap post-processing; `class_counts` configurable (default: counted on the support).
- Parity tests against tensors produced by the official DIaM and ClassTrans code (`tests/testing_data/few_shot/*_reference.pt`; generator kept outside the library).
- Examples `conf/examples/gfss_{prototype,diam,classtrans}.yaml`; methods documented in `user-guide/few-shot-segmentation.md`.

## Generalized few-shot segmentation (GFSS) — infrastructure

- New package `few_shot/`:
  - `hierarchy.ClassHierarchy`: mother → children mapping between a base model and its GFSS extension (one or several mothers, e.g. `{3: [3, 5], 4: [4, 6]}`; standard GFSS = `{0: [0, novel...]}`). Validates indices (mother is a base class and one of its children; novel classes contiguous after the base ones; no child shared by two mothers). Provides `new_to_old`, `project_new_to_old` (DIaM's `π_new2old` generalised from background to any mother) and `to_old_labels`.
  - `backbone.FrozenLinearHeadSegmenter`: splits a frozen smp model into decoder features and its 1×1 head (`weight`, `bias`), the feature space of DIaM/ClassTrans-style methods; rejects non-linear heads (smp U-Net 3×3) and stays in eval mode.
  - `base_method.BaseGFSSMethod`: method API (`setup`, `init_from_support`, `support_loss`, `adapt_to_query` for transductive methods, `forward`).
  - `methods.base_only.BaseOnly`: frozen base model that never predicts novel classes (floor of the tables / smoke test).
  - `metrics.GFSSMetrics` (torchmetrics): per-class IoU/precision/recall, `miou`, `miou_base`, `miou_novel`, `oem_score` (0.4·base + 0.6·novel), `locality` (accuracy on untouched classes relative to the base model) and `split_ceiling/<c>` (fraction of a child's true pixels the base model assigns to its mother).
- New `model_loader/gfss_model.GFSSModel` (`pl_model`): builds the base model from `model`, loads `gfss.base_checkpoint` (strict; `path` or `from_runner` + `seed`), freezes it and delegates to `gfss.method`. `trainer.fit` = adaptation on the support set (`train_dataset`); transductive methods adapt per test batch (`pl_trainer.inference_mode: false`); metrics logged as `test/...`/`val/...`; `val_dataset` optional.
- New `mode: build-fewshot-episodes` (`tools/few_shot/episodes.py`): fixed, nested support draws per (K, draw, novel class) from a window index, with a minimum novel-class fraction over valid pixels; writes the selected windows with `shots`, `draw`, `novel_class`, `novel_fraction`.
- ExperimentsRunner: new `episodes` axis (seed × (shots, draw)); writes one support window index per episode, injects it at `episodes.support_csv_key` (default `train_dataset.window_index_cache`) plus `episode.shots/draw`, runs in `ep_kKK_dDD_seed<seed>/`, keeps resume/overwrite; `RunResult` gains `shots`/`draw`; `summary.csv` gains `shots`/`draw` columns. New `summary_group_by` adds `mean[col=v]`/`std[col=v]` rows. `kfold` and `episodes` are mutually exclusive.
- New `utils/checkpoint_loading.py`: `load_pretrained_weights` (extracted from `DomainAdaptationModel._load_pretrained_weights`, which now delegates to it; loads with `weights_only=False`) and `resolve_checkpoint_from_runner` (best checkpoint of the run with a given seed from `runner_state.json`).
- Config dataclasses: `FewShotEpisodesConfig`, `GFSSConfig`, `GFSSCheckpointConfig` (`config_definitions/few_shot_config.py`), `ExperimentsEpisodesConfig` and `ExperimentsRunnerConfig.episodes`/`summary_group_by`.
- Docs: new `user-guide/few-shot-segmentation.md`; Experiments Runner page documents `episodes` and `summary_group_by`. Examples: `conf/examples/build_fewshot_episodes.yaml`, `conf/examples/gfss_base_only.yaml`.

## `_seed_subprocess_worker`: handle `@hydra.main`'s internal `SystemExit`

- `train()` is decorated with `@hydra.main`, which calls `sys.exit(0)` after the decorated function returns — a normal exit, but an uncaught `SystemExit` all the same. `_seed_subprocess_worker` didn't catch it, so every seed's subprocess exited via the uncaught-exception path instead of returning its result normally, and `trainer` was left unset for the metric-extraction code below (`trainer.callback_metrics`, `trainer.checkpoint_callback`, `trainer.current_epoch` all assumed a live `Trainer`).
- Fix: catch `SystemExit` around the `_train(cfg)` call — `code == 0` is treated as success (the normal `@hydra.main` exit) and anything else re-raised as a `RuntimeError` so real errors still fail the run. `trainer` is initialized to `None` beforehand and the metric-extraction code now guards every `trainer.*` access, so a worker that exits before producing a `Trainer` (e.g. erroring inside `_train` before `Trainer(...)` is constructed) reports `epochs=0` and empty metrics instead of raising `AttributeError` on `None`.
- Not covered by a new test in this change — `_seed_subprocess_worker` imports `train` locally (so it runs inside the spawned subprocess) and is exercised today only through `ExperimentsRunner`'s higher-level, mocked tests in `tests/test_experiments_runner.py`, none of which drive this specific path.

## LoRA fine-tuning: fix two bugs that made it unusable for vision segmentation models

Found and fixed while setting up a real LoRA run (Swin-T encoder + UPerNet decoder) for an external project — both bugs are in `fine_tuning.lora_utils._apply_lora` and only show up once you actually try to train, not at config-composition time.

- **Bug 1 — decoder/head stayed frozen.** `_apply_lora` called `get_peft_model(model, peft_config)` on the whole segmentation model (encoder + decoder + head) without `LoraConfig.modules_to_save`. PEFT freezes every parameter that isn't a LoRA adapter by default, so the decoder/head — not pretrained, and with no `nn.Linear` layers for LoRA to target (UPerNet's decoder/head are `Conv2d`) — stayed frozen for the whole run. Confirmed empirically before the fix: `tu-swin_tiny_patch4_window7_224` + UPerNet, `strategy: lora`, decoder 0/88 and segmentation_head 0/4 trainable param tensors.
  - Fix: `_apply_lora` now passes `modules_to_save` to `LoraConfig`, defaulting to the same `fine_tuning.trainable_modules` list already used by `freeze_backbone`/`linear_probe` (`["decoder", "head", "segmentation_head", "neck"]`), so one list drives all three strategies consistently. New `LoraAdapterConfig.modules_to_save` lets a run override it. After the fix: decoder 44/88 and segmentation_head 2/4 trainable.
- **Bug 2 — forward() crashed once modules_to_save was fixed and training actually started.** `_apply_lora` passed `task_type=TaskType.FEATURE_EXTRACTION` to `LoraConfig`. PEFT routes any recognized `task_type` to a task-specific `PeftModel` subclass; `PeftModelForFeatureExtraction.forward` has a hardcoded HuggingFace-style signature (`forward(self, input_ids=None, attention_mask=None, ...)`). Our models are plain `nn.Module`s with `forward(x)` (an image tensor) — training crashed with `SegmentationModel.forward() got an unexpected keyword argument 'input_ids'`.
  - Fix: don't pass `task_type` at all. Per `get_peft_model`'s own docstring ("any `nn.Module` can work, with the caveat that task-specific features … require the model to follow Transformers conventions"), an unset/unrecognized `task_type` routes to the generic `PeftModel`, whose `forward` is a clean `base_model(*args, **kwargs)` passthrough.
- Also fixed: Swin **V2** (`tu-swinv2_*`, unlike Swin V1) has a `cpb_mlp` (continuous position-bias MLP) *inside* each attention block. `_auto_detect_attention_linears`'s substring match on `"attn"` picks up its two `nn.Linear` layers too, under the generic `Sequential` indices `"0"`/`"2"` — not wrong (it's part of attention), but a different and riskier target than the standard `qkv`/`proj` projections (generic names, more likely to collide elsewhere in a model). Not a code change — documented in the new example and in the article repo's run config: set `target_modules: [qkv, proj]` explicitly for Swin V2 instead of relying on auto-detection.
- Tests: 4 new cases in `tests/test_fine_tuning.py::TestLoraStrategy` (modules_to_save default from `trainable_modules`, explicit `lora_config.modules_to_save` override, precedence between the two, `task_type` absent from the `LoraConfig` call).
- Docs: updated docstrings in `lora_utils.py` and `config_definitions/fine_tuning_config.py` (module docstring, `apply_fine_tuning_strategy` strategy table, `LoraAdapterConfig`/`FineTuningConfig` examples). `conf/examples/lora_segmentation.yaml` (new).

## OneCycleLR auto `steps_per_epoch` for datasets without `input_csv_path`

- `Model._compute_steps_from_config` now falls back to `len(self.train_ds)` when the train dataset config has no `input_csv_path` (and no `samples_per_epoch`/`grid_mode`). Before, OneCycleLR auto-configuration raised `Cannot determine steps_per_epoch` for window-indexed datasets such as `MBTilesMaskWindowedDataset` (`window_index_cache`). CSV-backed datasets keep using the CSV row count.
- Tests: 5 new cases in `tests/test_model_methods.py` (dataset-length fallback, missing/unsized dataset, CSV precedence, end-to-end OneCycleLR `total_steps`). Docs: OneCycleLR tip in `training-segmentation.md`.

## On-the-fly mask class remapping (`mask_class_mapping`)

- New `dataset_loader/mask_class_mapping.py`: `build_mask_class_lut` (validates a `{source: target}` mapping — ints or numeric strings in `[0, 255]`, `dict` or `DictConfig` — and returns a 256-entry `uint8` LUT; `None`/empty disables it) and `apply_mask_class_lut` (vectorized lookup; identity for unlisted classes; single pass, not chained).
- New optional `mask_class_mapping` parameter on `SegmentationDataset` (applied in the new `load_target_mask` hook; inherited by `SegmentationDatasetFromFolder` and `FullImageSegmentationDataset`) and on the windowed segmentation datasets: `CSVWindowedSegmentationDataset` (inherits the parameter, but applies it right after reading the window and overrides `load_target_mask` so it is applied only once), `RasterPatchDataset`, `MBTilesMaskWindowedDataset` (inherited by `MBTilesLulcInputMaskWindowedDataset`) and `LulcInputWindowedDataset`. Applied right after reading each mask window, before `n_classes == 2` binarization and augmentations, so the same mask rasters can be trained with merged/renamed/ignored classes without rewriting them (unlike the `remap_mask_classes` tool). Invalid mappings fail at dataset construction.
- `tools/mbtiles/alignment.read_mask_window`: new optional `class_lut` argument (applied before binarization).
- Config dataclasses `DatasetConfig` (inherited by `CSVWindowedDatasetConfig`), `RasterPatchDatasetConfig`, `MBTilesMaskWindowedDatasetConfig` and `LulcInputWindowedDatasetConfig` gain `mask_class_mapping: Optional[Dict[int, int]] = None`.
- `CSVWindowedSegmentationDataset` and `RasterPatchDataset` now accept and ignore `**kwargs`. Fixes `instantiate(OmegaConf.structured(CSVWindowedDatasetConfig))`, which failed with `unexpected keyword argument 'gpu_augmentation_list'` (field inherited from `DatasetConfig`).
- Fix: `CSVWindowedSegmentationDataset` could hang forever when windows were unreadable (e.g. missing files, or `root_dir` joined with absolute CSV paths). `load_image` caught *every* exception and recursed to the next index with no bound (a `RecursionError` was caught too), and image and mask were retried independently, so an item could pair one row's image with another row's mask. Now `load_image` lets read errors propagate and `__getitem__` retries the whole item on the next rows, bounded by the new `max_read_retries` parameter (default `10`, also in `CSVWindowedDatasetConfig`), catching only `rasterio.errors.RasterioError`/`OSError`, and raises `RuntimeError` when exhausted.
- Fix: `RandomCropSegmentationDataset` read-error handling (same pattern as above). `_get_grid_crop` recursed to the next tile with no bound and could hang forever; it now tries at most `max_retries` tiles (never more than the grid size) and raises `RuntimeError`. `_get_random_crop` swallowed every exception and, if all attempts failed, went on with `image = mask = None`; it now raises `RuntimeError` when no crop could be read, keeps image and mask from the same attempt (a failed mask read could previously pair a new image with an old mask), and sets `_last_crop_position` to the returned crop (it pointed to the last, possibly failed, attempt — used by `_read_hard_mask_crop`). Retries now catch only `rasterio.errors.RasterioError`/`OSError`, so programming errors propagate; `_read_crop` only logs read errors.
- Not covered: `MBTilesSoftLabelMaskWindowedDataset` (soft-label bags) and `RandomCropSegmentationDataset`.
- Docs: `website/docs/user-guide/mask-class-mapping.md` plus parameter rows in the four dataset pages; example `conf/examples/mask_class_mapping.yaml`.
- Tests: `tests/test_mask_class_mapping.py` (new, 26 tests incl. `SegmentationDataset`/`SegmentationDatasetFromFolder`; 100% coverage of the new module) plus integration tests in `test_csv_windowed_dataset.py`, `test_raster_patch_dataset.py`, `test_mbtiles_mask_dataset.py` and `test_lulc_input_dataset.py`.

## Mean-Teacher AIO2 Baseline (Liu et al., TGRS 2024)

- New noisy-label training baseline, cross-checked against the [official reference implementation](https://github.com/zhu-xlab/AIO2) (not the paper text alone — several details, like the ACT window sizes and the checkpoint/resume design, are only visible in the code):
  - `utils/act_trigger.py`: `ACTTracker` — Adaptive Correction Trigger, a near-verbatim port of `early_learning_detection.py`. Detects, without ground truth, the epoch to stop warm-up and start online correction, via sliding-window local linear regression + exponential-saturation curve fit on the teacher's training accuracy. Default `window_sizes=[10, 20, 30, 40]` matches the official README's published example; the buffer `z` from the paper's §2.3 is **not a free hyperparameter** — the official code derives it as `mean(window_sizes)`.
  - `utils/o2c_correction.py`: `online_object_correction` — Online Object-wise label Correction (O2C), generalized to multiclass (the official implementation is binary-only, building footprints, one foreground class — there is no multiclass version in the paper or the code). Per class in `classes_to_correct`, finds connected components of the teacher's prediction that don't overlap the noisy label's own pixels of that class and proposes adding them. Two decisions needed only because of the multiclass generalization (both documented in the docstring and the article repo's decision log, neither has support from the original paper): a configurable `conflict_resolution` (`priority_order` or `teacher_confidence`) for when two classes propose the same pixel, and a "fixed classes" restore step — replicated verbatim from `tools.region_correction.correction.apply_region_correction` (SAM/SLICO) — that protects any pixel whose *original* class isn't in `classes_to_correct`, regardless of what was proposed for it (the first draft of this function got this backwards, gating eligibility by which class could *propose* rather than which pixel could *change*; caught before landing). `filter_size` erodes new-object boundaries instead of emitting the official code's continuous soft labels, since `WeightedDiceCrossEntropyLoss` needs a hard target.
  - `custom_models/mean_teacher_wrapper.py`: `MeanTeacherWrapper` (plain `nn.Module`, mirrors the `BaseDomainAdaptationMethod` domain-logic/LightningModule split) — student + EMA teacher pair, same decay-warmup formula as `EMACallback`. `ema_update` only touches `.parameters()`, never BatchNorm running-stat buffers, matching a property of the official `update_ema_variables` (documented, not silently "fixed").
  - `model_loader/mean_teacher_model.py`: `MeanTeacherModel(Model)` — orchestrates both phases. **Two-phase, two `Trainer.fit()` calls**, mirroring the official code's two CLI invocations (`--resume`/`--resume_from_detection`) rather than an in-run weight rewind: phase 1 (warm-up) tracks the teacher's train IoU, checkpoints periodically, and self-stops (`trainer.should_stop = True`) the epoch ACT triggers; phase 2 (`model.o2c_active = True`, reload via `Trainer.fit(model, ckpt_path=...)` — native optimizer-state restore) applies O2C every training step. `find_nearest_checkpoint` picks the nearest warm-up checkpoint at or before the trigger epoch for the phase-1 → phase-2 handoff. Simplification vs. the plan first drafted for this baseline: no separate `ACTCheckpointCallback` — ACT needs the *teacher's* training accuracy specifically (the base `Model` class's own metrics reflect the student), which only this LightningModule can compute directly; a generic callback would need just as much coupling to model internals for no real separation of concerns.
  - Loss: reuses `WeightedDiceCrossEntropyLoss` (already existed) — no new loss class for this baseline, unlike Zhu2019.
  - `MeanTeacherModel`: new `correct_base` config (`"iter"` default, or `"epoch"`) — matches the official code's other supported correction-timing mode, independent of `correct_model` (which network) and orthogonal to it. `"iter"` recomputes the correction source every training step from the live network state (true "online", nothing cached). `"epoch"` takes one frozen, no-grad snapshot of the source network per epoch (`on_train_epoch_start`) and reuses it for every batch that epoch, amortizing the forward + connected-component cost from per-batch to per-epoch × unique images. Caching *across* runs was considered and rejected — the correction is a function of that run's specific teacher trajectory (seed/batch-order/EMA history dependent), so a cached correction from one run is invalid for another, unlike the SAM/SLICO mask cache elsewhere in this project (SAM is fixed throughout training; the AIO2 teacher co-evolves with it, so there's no stable cross-run cache key). Discussion recorded in `website/docs/user-guide/mean-teacher-aio2.md` ("When to cache").
- `conf/examples/mean_teacher_aio2.yaml`, `website/docs/user-guide/mean-teacher-aio2.md` (incl. a caution box: AIO2 is designed for *incomplete* label noise — missing objects — not the geometric boundary-misclassification noise in this project's data; kept as a baseline anyway since showing a false-negative-oriented SOTA method doesn't solve a different noise type is itself a useful result, but flagged so it isn't presented as a like-for-like comparison).
- Also added `conf/examples/zhu2019_boundary_relaxation.yaml`, missed when `BoundaryLabelRelaxationLoss` first landed.
- Tests: `tests/test_act_trigger.py`, `tests/test_o2c_correction.py`, `tests/test_mean_teacher_wrapper.py`, `tests/test_mean_teacher_model.py` (24 + 19 + 19 + 47 = 109 tests). 100% coverage on all four new modules.
- Design decisions (conflict resolution needing a pilot, the noise-type mismatch, the fixed-classes fix) are also logged in the article repository (`doutorado_artigo_sam_noisy_labels/descricao_novos_experimentos.md`, "Adendo" section) as they were made, for traceability back to the paper's methodology writeup.

## Boundary Label Relaxation Loss (Zhu et al., CVPR 2019)

- New `custom_losses/boundary_relaxation_loss.py`: `BoundaryLabelRelaxationLoss`, the label-relaxation component of Zhu, Y. et al., "Improving Semantic Segmentation via Video Propagation and Label Relaxation," CVPR 2019 (video propagation, the paper's other contribution, is out of scope — no video sequences in this project's remote-sensing data). For each pixel, instead of maximizing the probability of its single annotated class, the loss maximizes the probability mass assigned to the *union* of classes present in its hard label's 3×3 neighbourhood: `L = -log(Σ_{C∈N} P(C))`. On interior pixels (all 3×3 neighbours share the centre's class, `|N|=1`) this is an exact algebraic reduction to standard cross-entropy — not a separate loss blended in — so it's a strict generalization, verified by a dedicated test comparing against `F.cross_entropy` bit-for-bit within tolerance.
- Neighbourhood membership is computed with a single `F.max_pool2d(one_hot_label, kernel_size=3, stride=1, padding=1)` call — no per-pixel Python loop or `F.unfold` needed. `ignore_index` pixels (default 255, matching `WeightedDiceCrossEntropyLoss`/`Model._soft_to_hard_masks` convention elsewhere in this project) are excluded both from the loss mean and, by zeroing their one-hot row before the max-pool, as a neighbour-class source for adjacent valid pixels — an ignored region can't leak a spurious "relaxed" class into a valid neighbour's target set.
- No new hyperparameter beyond the (fixed, 3×3) neighbourhood window, matching the original paper — only `num_classes` and `ignore_index` are configurable.
- Registered as `BoundaryLabelRelaxationLossConfig` in `config_definitions/loss_config_definition.py` (`group="loss", name="boundary_relaxation_loss"`), plugs in via the existing simple-loss path (`cfg.loss` → `instantiate`) — no `Model` subclass required, works directly against the hard-label batches already produced by TVS-style datasets.
- Tests: `tests/test_boundary_relaxation_loss.py` (new, 15 tests) — output contract, gradient flow, exact CE-reduction on interior-only labels, relaxation actually lowers loss vs. plain CE on a checkerboard border case, `ignore_index` handling (incl. all-pixels-ignored edge case), custom `mask_key`/`ignore_index`, and the inherited `Loss.forward()` wrapper contract.
- Docs: `website/docs/user-guide/boundary-label-relaxation.md`.

## SAM/SLICO: pluggable image source, SLICO threading, SAM prefetch

- New `tools/mbtiles/image_source.py`: `mbtiles_path` (SAM and SLICO) and each entry of `lulc_paths` now accept four forms — a single file path (existing behavior, unchanged — MBTiles, VRT, or any rasterio-readable raster); a directory matched by spatial bounds (`{directory, extensions, recursive, match_by: "bounds"}`, the default); a directory matched by filename basename against the mask tile (`match_by: "basename"` — no file is opened to build the index, just listed); or a CSV manifest, one row per tile (`{csv_path, path_column, mask_path_column, default_crs}`) with a required `path` column, an optional `mask_path` column for direct tile-keyed lookup, and optional `minx,miny,maxx,maxy[,crs]` columns for bounds-based fallback — mirrors the wide `tile_id,image_path,mask_path,<lulc columns>` CSV convention already used by `tools.soft_labels`. `resolve_image_source()` dispatches (dict discriminated by `directory` vs `csv_path` key); all three multi-file forms resolve to `TiledImageSource`, whose `resolve_candidates()` tries a direct tile-keyed lookup first (basename or CSV `mask_path` — an O(1) dict lookup, no spatial computation) before falling back to bounds-based search. `read_source_aligned_to_mask_window` (`tools/mbtiles/alignment.py`) composites the resolved candidate(s) into the destination window (first file with data wins per pixel) — no new dependency (no GDAL/osgeo bindings in this project; built on `rasterio.vrt.WarpedVRT`, reusing the existing single-file warp path per candidate).
- SLICO: new `n_workers` config field — tiles are processed concurrently via `ThreadPoolExecutor` when `>1` (default 1 = unchanged sequential behavior). Parallelism is at **tile** granularity, not chunk: each tile writes to its own output file, so there's no shared-file write contention to lock around. `skimage.segmentation.slic`'s inner loop is Cython and releases the GIL, as does rasterio I/O, so this is real wall-clock parallelism, not just concurrency. Tiles are ordered largest-estimated-chunk-count first (`_estimate_n_chunks`) before dispatch, for load balancing across uneven per-tile chunk counts — same rationale as the chunk-level `ProcessPoolExecutor` precedent in `doutorado_disciplina_deep_learning_artigo/02-experimentos/scripts/build_sam_corrected_knn_dataset.py`, adapted to tile granularity here because that script's chunk-level stage never wrote to a shared output file (ours does, so tile-level is the safe granularity). Verified with a real (unmocked) test: threaded and sequential runs produce byte-identical output masks (`tests/test_slico_label_corrector_integration.py`).
- SAM: new `points_per_batch` config field (default 64, matches `SamAutomaticMaskGenerator`'s own default) — exposes AMG's internal point-prompt batching, previously silently defaulted. New `prefetch` config field (default `True`): the next chunk's aligned imagery/LULC read runs on a background thread while SAM processes the current chunk, overlapping I/O with GPU compute. This is not cross-image batching — SAM's public API (`SamAutomaticMaskGenerator.generate()`) still processes one image per call, so GPU compute time is unchanged; prefetch only hides the I/O wait between calls. `SamLabelCorrector._process_chunk` was split into `_read_chunk_inputs` (I/O, opens its own dataset handles — safe to call from a background thread, no handle shared with the caller) and `_run_sam_and_correct` (cache lookup/SAM inference/correction/write, stays on the calling thread since CUDA context and the GIL make cross-thread GPU calls pointless).
- Tests: `tests/test_image_source.py`, `tests/test_alignment_tiled_source.py` (new); `tests/test_sam_label_corrector.py`, `tests/test_slico_label_corrector.py` extended for the new config fields and restructured internals; `tests/test_slico_label_corrector_integration.py` (new, unmocked end-to-end threaded-vs-sequential equivalence check). 100% coverage on all touched/new modules.
- **Renamed** `include_bags` → `include_base_mask`, and `apply_region_correction`/`apply_sam_correction`'s `bags_raw` parameter → `base_mask`, in the shared core and both SAM/SLICO configs. The old names assumed the mask being corrected was always the specific topographic-vector-source ("BAGS") dataset from the original experiment; `masks_dir` can point at any mask, so the API shouldn't bake in that assumption. Pure rename — no behavior change, values/algorithm unaffected.

## SLICO Label Correction

- Added `pytorch_segmentation_models_trainer/tools/slico_correction/` package with `SLICOLabelCorrectionConfig` and `SlicoLabelCorrector`. Region-generation ablation of SAM label correction: majority-vote consensus and per-class eligibility rule are unchanged (both now call the shared `apply_region_correction`), only the region partition source differs — SLICO (zero-parameter SLIC superpixels, `skimage.segmentation.slic`) instead of SAM AMG.
- `n_segments` (default 1000 per 256×256 patch, ~65 px/segment) is a density anchor scaled to the actual chunk area processed, so superpixel granularity stays constant regardless of `chunk_size` — a deliberately fine, fixed oversegmentation independent of how many masks SAM produces for the same patch, keeping the two region generators comparable without one depending on the other having run.
- Optional `match_sam_cache_dir`: reuses an existing SAM segment cache's mask count as `n_segments` per chunk, for secondary granularity-matched sensitivity analysis (falls back to the density default when no cached SAM entry exists for that chunk).
- New CLI command `build-slico-corrected-masks <yaml_path>`, registered alongside `build-sam-corrected-masks`.
- Example config at `conf/examples/slico_label_correction.yaml`.
- 100% test coverage (`tests/test_slico_label_corrector.py`).

## Region Correction Refactor

- Extracted the majority-vote correction core shared by SAM and SLICO into `pytorch_segmentation_models_trainer/tools/region_correction/`: `apply_region_correction` (generator-agnostic — accepts either a SAM-style list of possibly-overlapping mask dicts, processed exactly as before, or a dense SLIC-style integer label map via a new vectorized path, since a non-overlapping partition needs no per-region ordering), `parse_correction_targets`, and `chunk_cache_key`.
- Added `LabelMapCache` (NPZ cache for a single dense label map) alongside a renamed `SegmentListCache` (the former `SAMSegmentCache`, unchanged format) — a superpixel partition is one array of the mask's shape, not a per-region list, so it needs its own cache format.
- `tools.sam_correction`: `apply_sam_correction` and `SAMSegmentCache` keep their public names/signatures and behavior — they now delegate to the shared core internally. No behavior change; existing tests (`tests/test_sam_label_corrector.py`) pass unmodified.
- 100% test coverage on the new shared core (`tests/test_region_correction.py`).

## PyTorch upgrade to 2.13

- Unpinned `torch`/`torchvision` (already unpinned) now resolve to **2.13.0 / 0.28.0** — the default PyPI Linux wheel bundles CUDA 13.0 (`+cu130`), which requires compute capability sm_75+ (Turing or newer). Tesla V100 (Volta, sm_70) is **not** supported by this default build.
- Bumped `pytorch-toolbelt` pin from `==0.4.3` (2022) to `>=0.8.0` — the old pin predated years of torch internal-API changes and was a compatibility risk at this jump.
- Added `[tool.uv] conflicts` forking the `gpu-ml` extra (cuml/cucim/cupy — RAPIDS) into its own lock resolution branch. RAPIDS transitively pins the CUDA stack to the 12.x line (`cuda-toolkit<13.dev0` via `libraft-cu12`), which was silently forcing `torch` back down to 2.4.1 (the last CUDA-12-compatible PyPI release) whenever `uv lock` resolved the whole project together. `gpu-ml` was never installed alongside real torch in CI anyway (mocked), so this fork has no behavior change there.
- **V100/Volta users**: install the CUDA 12.6 build explicitly — `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126` — after `uv sync`. A `[tool.uv.sources]`-based extra to automate this per-host was attempted and reverted: uv has no way to express "default index normally, override only for one extra" without declaring full mutual exclusion between extras (`[tool.uv.conflicts]`), which would leave the *default* `uv sync` with no torch at all — worse than a documented manual command.
- Documented the CUDA 13.0 default / sm_75+ requirement and the V100 (Volta, sm_70) cu126 override in `README.md` ("CUDA / GPU Compatibility") and `website/docs/getting-started/installation.md` ("CUDA and GPU Compatibility"). Also refreshed that page's stale `cu118`-era troubleshooting snippet to `cu130`.

## Bug fixes (torch 2.13 / dependency upgrade fallout)

- `BboxTileMerger.__init__` (`tools/detection/bbox_handler.py`) assigned `self.device`, which broke under `pytorch-toolbelt>=0.8.0`: its `TileMerger` base class now exposes `device` as a read-only property derived from `self.image` (unused by this box-only subclass). Fixed by storing to `self._device` instead.
- `EvidentialUncertaintyVisualizationCallback._make_figure` (`custom_callbacks/edl_callbacks.py`) called `matplotlib.cm.get_cmap`, removed in the matplotlib version pulled in by the upgrade. Replaced with `matplotlib.colormaps["plasma"]`; dropped the now-unused `import matplotlib.cm as cm`.
## Bug fixes

- Fixed `README.md`'s "Open Config Builder" link, which pointed at the docs site root instead of the `/config-builder/` subpath where the Config Builder is actually deployed. Added a separate "Documentation" link alongside it.
- Fixed a stale reference to `.github/workflows/deploy-config-builder.yml` in `README.md`; the deploy workflow was consolidated into `deploy.yml`.

## CI

- Bumped pinned GitHub Actions across all workflows (`codeql-analysis.yml`, `python-app.yml`, `python-publish.yml`, `deploy.yml`, `web-tests.yml`) to their latest major versions, clearing the "Node.js 20 is deprecated" run warnings (actions were being force-run on Node 24 despite targeting Node 20). Also unified `github/codeql-action` init/autobuild/analyze on the same major (`v4`), fixing a separate "steps use different action versions" warning, and got ahead of the `codeql-action` v3 deprecation (December 2026).
- Added an explicit `permissions: contents: read` block to `python-app.yml`, `python-publish.yml`, and `web-tests.yml`, resolving 6 open `actions/missing-workflow-permissions` findings under Security → Code quality (none of the three needs write access to the default `GITHUB_TOKEN`). `deploy.yml` and `codeql-analysis.yml` already declared their own scoped permissions.

# Version 1.4.0 - 2026-08-13

## WRS sqrt Sampler Weights

- Added `compute_class_weights_from_proportions(props, formula)` to `tools/sampling/weight_calculator.py`. Supports two formulas: `sqrt_inverse_freq` (article-validated, smoother rare-class upweighting) and `inverse_freq` (linear). Zero-frequency classes are handled gracefully (treated as infinite frequency → zero contribution).
- New CLI command `compute-sampler-weights <yaml_path>` with `source: topographic_vector_source` mode (reads `c0..c{N-1}` columns from the coreset CSV).
- Example config at `conf/examples/compute_sampler_weights.yaml`.
- 100% test coverage (`tests/test_weight_calculator.py`).

## Hybrid Coreset Selection

- Added `tools/coreset/vector_selector.py` with five stateless selection primitives: `compute_intersection_areas`, `select_by_vector_intersection`, `fd_embedding_select` (K-Means round-robin FD), `lc_fd_select` (top-entropy LC + FD), `entropy_sweep_select`.
- Added `tools/coreset/hybrid_coreset_selector.py` with `HybridVectorCoresetConfig`, `VectorSelectionStep`, `EmbeddingSelectionStep` dataclasses and `HybridVectorCoresetSelector.select()` orchestrator. Selection proceeds in three phases: spatial vector intersection → embedding FD/LC-FD → entropy sweep. Each selected patch is tagged with its `selection_step`.
- New CLI command `select-hybrid-coreset <yaml_path>` registered in `cli.py`.
- Example config added at `conf/examples/hybrid_coreset.yaml`.
- Exports added to `tools/coreset/__init__.py`.
- 100% test coverage (`tests/test_vector_selector.py` + `tests/test_hybrid_coreset_selector.py`, 41 tests).

## SAM Label Correction

- Added `pytorch_segmentation_models_trainer/tools/sam_correction/` package with `SAMLabelCorrectionConfig`, `SAMSegmentCache`, `SamLabelCorrector`, and `apply_sam_correction`.
- `apply_sam_correction`: pure-function majority vote within each SAM AMG segment across the original topographic vector source and optional auxiliary LULC rasters. Non-target pixels are never modified. Masks processed ascending by `(predicted_iou, area)` so higher-confidence segments overwrite.
- `SAMSegmentCache`: NPZ-based segment cache keyed by tile/window coordinates. Disabled when `cache_dir=""`. Old-format files (missing `iou_N` arrays) are rejected gracefully.
- `SamLabelCorrector.run()`: orchestrates tile-level processing with `tqdm` progress, parallel target output directories, and optional chunk-level caching for multi-run experiments. Supports `start_idx`/`end_idx` for multi-GPU splits.
- New CLI command `build-sam-corrected-masks <yaml_path>` (registered in `cli.py`). Validates SAM checkpoint presence before starting.
- Example config added at `conf/examples/sam_label_correction.yaml`.
- 100% test coverage across all new modules (`tests/test_sam_label_corrector.py`, 37 tests).

## Optuna Hyperparameter Search

- Added `OptunaRunner` (`tools/experiments_runner/optuna_runner.py`): integrates [Optuna](https://optuna.org/) HPO into the `ExperimentsRunner` pipeline. Configure via `experiments_runner.optuna_search` in any training YAML.
- Supports four search param types: `float` (with optional log-scale), `int` (with optional step), `categorical`, and `config_block` — the last allows swapping entire config subtrees (loss function, scheduler, optimizer) where different choices have heterogeneous parameters.
- Five samplers available: `TPE` (default, Bayesian), `GP` (Gaussian Process), `CmaES`, `Random`, and `Grid`.
- Study persistence and automatic resume via SQLite (`storage: sqlite:///study.db`). Pointing to an existing database with the same `study_name` resumes from where it left off.
- After each trial, an incremental `trial_summary.csv` is written. At study end: `best_trial_config.yaml` (full config with best HPs), `param_importances.json` (fANOVA scores), and four Plotly HTML visualisation files under `plots/`.
- Mode B: when `seeds` or `n_runs` is also set in the runner block, a standard seed-loop run is automatically executed with the best trial's config after HPO completes.
- `ExperimentsRunner._run_single` now accepts optional `run_cfg` and `output_dir` parameters to bypass `_build_run_cfg` — enables `OptunaRunner` to inject trial-specific configs without mutating the parent config.
- `ExperimentsRunner._validate` no longer requires `seeds`/`n_runs` when `optuna_search` is present (Optuna manages its own `n_trials`).
- Added `config_definitions/optuna_config.py` with `OptunaSearchConfig` and `SearchParamConfig` dataclasses.
- New dependencies: `optuna>=3.0.0`, `plotly>=5.0.0`.
- Example config: `conf/examples/optuna_search.yaml`.
- Docs: `website/docs/user-guide/optuna-search.md`.

## Bug fixes

- Fixed CI failure introduced by the Optuna integration: `optuna` and `plotly` were only added to `requirements.txt`, not to `pyproject.toml`'s `dependencies` (the source `uv sync --frozen` actually installs from), so `tests/test_optuna_runner.py` failed to collect with `ModuleNotFoundError: No module named 'optuna'`. Added both packages to `pyproject.toml` and regenerated `uv.lock`.

## Model

- `Model.get_model()` now supports `zero_init_extra_input_channels: true` as a top-level config key. When set, the weights of input channels beyond the first 3 in the first `Conv2d` are zeroed after instantiation. This ensures that models extended with extra input channels (e.g. one-hot LULC bands appended to RGB) behave identically to the 3-channel RGB baseline at epoch 0, instead of inheriting the cyclic-averaging initialization that `segmentation_models_pytorch` applies by default when `in_channels > 3`. See `conf/examples/multichannel_zero_init_segmentation.yaml` for a full working example.

## MBTiles Mask Dataset

- `MBTilesMaskWindowedDataset` now accepts `mask_base_path` parameter: when set,
  relative mask paths stored in `window_index_cache` are resolved against this
  base directory. Absolute paths in the CSV are left unchanged, so existing
  configurations continue to work without modification.
- `MBTilesMaskWindowedDataset` now accepts `window_index_cache` CSV/Parquet files
  with a square `patch_size` column instead of requiring `width` and `height`,
  allowing coreset/sampling window CSVs to be used directly while preserving the
  existing `width,height` cache format.
- `MBTilesMaskWindowedDataset` can also load `window_index_cache` rows expressed
  as world-coordinate bounds (`minx`, `miny`, `maxx`, `maxy`) in the mask CRS,
  converting them to rasterio windows. The `tile_minx/tile_miny/tile_maxx/
  tile_maxy` naming used by sampling outputs is accepted as a bounds alias, and
  `window_index_mask_path_key` supports CSVs whose mask path column is not named
  `mask_path`.
- Added `MBTilesSoftLabelMaskWindowedDataset`, which reads RGB from MBTiles,
  aligns BAGS/LULC sources to each mask-referenced window, and computes
  `P_soft`/`W_conf` on the fly for E3-E5-style soft-label experiments without
  pre-exporting RGB or materializing soft-label GeoTIFFs.

## LULC Input Dataset

- Added `MBTilesLulcInputMaskWindowedDataset`, which reads RGB from MBTiles,
  aligns external LULC rasters/VRTs to each mask-referenced window, one-hot
  encodes them, and concatenates them with RGB for E2-style experiments without
  pre-exporting RGB tiles.

## Experiments Runner

- `ExperimentsRunner` now collects Lightning metric keys logged with the current
  suffix convention (`loss/val`, `JaccardIndex/val`, etc.) in addition to the
  legacy prefix convention (`val/loss`), so `summary.csv` includes the metrics
  emitted by `Model.log_dict`.
- `Model._compute_loss()` now unwraps direct loss functions that return
  `(loss, extra_info)`, matching the framework `Loss` base class contract used
  by `SoftLabelWeightedCELoss`.

## CoreSet Selection — Sampler Weight Integration

- `CoreSetSelector.compute_sampler_weights(df, cap=0.25, class_dist_column="class_dist_json", weight_column="sampler_weight")` added: computes per-patch inverse-class-frequency weights for `WeightedRandomSampler`, measured over the selected coreset subset. Non-selected patches get weight 0.0; selected patches are capped at `cap` to prevent rare-class dominance. Implements the `sampler_weight_v3` recipe used in the coreset experiments — previously only available in external scripts.

## CoreSet Selection — Feature Activation

- `score_fa` now follows the paper's gamma-based FA formula:
  `gamma_i = -(1 - mu_i) * log(sigma_i + eps)` and
  `s_i^FA = 1 - minmax(gamma_i)`, replacing the previous
  `mu_scaled * sigma_scaled` approximation and matching the reference
  implementation's raw mean/std gamma calculation.

## Embedding Extraction

- `extract_embeddings` now wraps the DataLoader inference loop with a `tqdm` progress bar (per-batch, with total count) so extraction progress is always visible for large pools.

## CoreSet Selection — GPU Acceleration

- `CoreSetConfig` gains `device: Optional[str] = None`; `None` auto-selects
  CUDA when available, `"cpu"` forces CPU, `"cuda"` forces GPU.
- `score_cb` dispatches to `_score_cb_gpu` (torch float32 tensors, full greedy
  loop on device) or `_score_cb_cpu` (numpy float64) based on resolved device.
  GPU path is equivalent to CPU but uses float32 — minor tie-breaking differences
  at identical entropy values are expected.
- `score_fd` uses the framework's `MiniBatchKMeans` (GPU-accelerated, batched
  K-Means++) instead of sklearn when device resolves to CUDA; elbow search and
  final clustering both run on GPU.
- `tqdm` progress bars added to `score_cb` (per-patch) and `score_fd` (per-k
  elbow search) for visibility on large pools.

## CoreSet Selection — Spatial Diversity & Pool Filtering

- `CoreSetConfig` gains `fd_use_spatial: bool = False`: when `True`, `score_fa`
  and `score_fd` append normalised `(lat_norm, lon_norm)` from the tile centroid
  to the embedding matrix before FA scoring and FD K-Means clustering.
  `score_lc_fd` and `score_fa_cb` inherit the flag automatically because they
  delegate to `score_fd` / `score_fa` internally.
- `CoreSetConfig` gains `cb_use_spatial: bool = False`: when `True`, `score_cb`
  appends normalised `(lat_norm, lon_norm)` derived from tile centroid
  (`tile_minx/maxx/miny/maxy`) to the class-frequency vector before greedy
  entropy maximisation, enforcing geographic spread alongside class balance.
- `CoreSetConfig` gains `exclude_low_entropy: bool = True`: when `False`,
  patches with `has_low_entropy=True` are kept in the pool, recovering
  homogeneous patches (e.g. solid built-up areas) previously discarded by the
  entropy threshold. Hard exclusion of `has_mask_border_nodata`,
  `has_image_black_border`, and `has_high_nodata` is always applied.
- `CoreSetSelector.select()` now applies exclusion filters internally before
  scoring, so callers pass the full `balanced_dataset.csv` and control
  filtering via config instead of pre-filtering externally.

## CoreSet Selection — Embedding Sources

- `CoreSetConfig` gains `parquet_path: Optional[str]`; when set and
  `embedding_column` is absent from the input DataFrame, `CoreSetSelector`
  auto-merges embeddings from the Parquet file (join on `image_path`,
  `row_off`, `col_off`) before scoring — no manual merge needed for FA/FD
  methods when coming from the local pipeline.
- `PostgresConfig` gains `fetch_embeddings: bool = False`; when `True`,
  `PostgresReader` includes the embedding column in the SELECT query and parses
  pgvector values (list, ndarray, or `"[…]"` string) to `float32` numpy arrays.

## CoreSet Selection

- Added `tools/coreset/` module implementing 6 model-agnostic core-set selection
  methods from Nogueira et al. 2026 (IEEE Access, DOI 10.1109/ACCESS.2026.3659734):
  LC, CB, FA, FD, LC/FD hybrid, FA/CB hybrid.
- `CoreSetSelector` takes `balanced_dataset.csv` as input and outputs a CSV with
  `coreset_score` and `coreset_selected` columns for hard-budget selection of the
  most informative training patches.
- `CoreSetConfig` dataclass controls method, budget (fraction or count), embedding
  column, FD K-selection strategy, and hybrid mixing coefficients.
- New CLI command `select-coreset <yaml_path>` for YAML-driven pipeline integration.
- `vendi_score.py`: optional Vendi-score-based K selection for the FD method
  (default is elbow, matching the existing `class_freq_clustering` module).
- LC and CB methods operate on pre-computed `class_entropy`/`class_dist_json`
  columns (no mask I/O — runs in seconds on 100k+ patches).
- FA and FD methods consume pre-computed embeddings column (e.g. DINOv2 output
  from `embedding_extractor.py`); raise `ValueError` loudly when not provided.
- Added `conf/examples/coreset_local.yaml` reference config.

## Balanced Dataset Sampling

- Added `num_workers` field to `BalancedDatasetConfig` (default 8) to control thread parallelism for
  mask-stats and exclusion loops.
- Replaced serial `iterrows` loops in `_compute_mask_stats` and `_apply_exclusions` with
  `ThreadPoolExecutor.map`, giving ~2–3× throughput improvement on I/O-bound raster reads.
- Added `tqdm` progress bars to all three parallel loops (`mask stats`, `border nodata`,
  `black border`) so long runs show live throughput and ETA.

## Tutorials and notebooks

- Added a new `website/docs/tutorials/` section that indexes notebook-based
  walkthroughs alongside the existing user guide and examples.
- Added starter notebooks under `notebooks/` for quickstart, Potsdam
  windowed segmentation, and tiled inference/export, so users can follow a
  practical path from data preparation to prediction.
- Linked the tutorials section from the docs introduction so the notebook
  path is discoverable from the main documentation entry point.

## H3 Spatial Val/Test Split

- Added `pytorch_segmentation_models_trainer/utils/h3_val_test_split.py` implementing
  the §5.1.2 Dataset Partitions protocol: assigns GeoTIFF patch centroids to H3
  resolution-7 cells (≈1.4 km edge), then uses 20 000-trial random search with
  frozenset deduplication to find the H3-cell-intact split whose validation class
  distribution is closest to the full set (target val ≈ 20%).
- Added `filter_weak_training_tiles` to exclude training tiles within a 1 km
  buffer of any val/test patch via geopandas spatial join.
- `train_csv` parameter is optional in `run()`; omit to skip training filtering entirely.
- Added `split-manual-patches` CLI command (via `pytorch-smt-tools`) with options
  for `--val-fraction`, `--class-col`, `--h3-resolution`, `--seed`, `--n-trials`,
  `--train-csv`, `--buffer-m`.
- Added `h3>=3.7.0,<5` to `requirements.txt` and `pyproject.toml` dependencies.
- 45 unit/integration tests in `tests/test_h3_val_test_split.py`; 100% coverage on
  new module.

## Soft Labels - BAGS border confidence for Experiment E5

- Added BAGS-based `w_border_carta` support to soft-label confidence maps:
  `compute_w_conf` now accepts `bags_mask` and `border_radius` and computes
  `min(1, d_carta / R)` from the 3x3 morphological boundary of the BAGS mask.
  The legacy argmax-based border remains the default when no BAGS mask is
  provided.
- Added `--image-key`, `--mask-key`, repeatable `--lulc-key`, and
  `--border-radius` to the `build-soft-labels` CLI. The source CSV is now a
  wide one-row-per-tile file; the soft label is an equal vote over `mask_key`
  plus the listed `lulc_keys`.
- Added `mask_key`, `lulc_keys`, and `border_radius` to
  `SoftLabelCachedDataset` and `SoftLabelCachedDatasetConfig`, so lazy
  full-tile and windowed reads can use the same E5 confidence formula without
  rebuilding the P_soft cache.
- Updated `conf/examples/soft_label_cached.yaml` and the soft-label training
  guide with functional Experiment E5 examples.

## Soft Labels — SoftLabelCachedDataset with windowed read

- Added `SoftLabelCachedDataset` in `dataset_loader/soft_label_cached_dataset.py`:
  accepts the same wide `sources_csv` format as `build-soft-labels`
  (`tile_id, image_path, mask_path, <lulc columns...>`), computes P_soft
  lazily on first access (atomic `.tmp → rename` write, safe for multi-worker
  DataLoaders), and reads from the GeoTIFF cache on subsequent accesses.
  W_conf is recomputed on every access from the cached P_soft so that `alpha`,
  `entropy_norm`, and `use_border` can be changed without invalidating the cache.
- Added windowed read mode (two strategies):
  1. `patch_size` / `patch_stride` — enumerates a regular grid of non-overlapping
     (or strided) patches across every tile.
  2. `windows_csv` — reads an explicit list of windows from a CSV, taking priority
     over `patch_size` when both are given.  `windows_coord_type="image"` reads
     pixel row/col offsets (`row_off, col_off, patch_h, patch_w`); `"world"` reads
     geographic bounding boxes (`minx, miny, maxx, maxy`) with an optional `crs`
     column — when `crs` differs from the tile's CRS,
     `rasterio.warp.transform_bounds` reprojects the bounds automatically.
     In both modes only the requested window is loaded into memory; the full-tile
     P_soft cache is still stored as a single GeoTIFF.
- Added `SoftLabelCachedDatasetConfig` dataclass in
  `config_definitions/dataset_config.py` for Hydra integration.
- Added `conf/examples/soft_label_cached.yaml` with full-tile and windowed
  config examples.
- 100% test coverage (39 tests in `tests/test_soft_label_cached_dataset.py`).

## Soft Labels — entropy_norm parameter (Experiment E4)

- Added `entropy_norm: str = "max_entropy"` parameter to `compute_w_conf`,
  `process_tile`, and `run` in `tools/soft_labels/build_soft_labels.py`.
  When `entropy_norm="minmax"`, applies per-tile min-max normalisation to the
  uncertainty map before computing `w_entropy` (LaTeX Eq. 9–10):
  `U_norm(i) = (U(i) - min U) / (max U - min U)`, `w_entropy(i) = 1 - U_norm(i)`.
  Default `"max_entropy"` preserves the previous behaviour `1 - H/log(C)`.
  When all pixels share the same entropy (degenerate case), `w_entropy=1.0` for all.
- Added `--entropy-norm` CLI option to `build-soft-labels` command with choices
  `max_entropy` (default) and `minmax`.  Use `--entropy-norm minmax` for Experiments E4/E5.

## LULC Input Dataset

- Added `LulcInputDataset` in `dataset_loader/lulc_input_dataset.py`: reads an
  RGB image and an arbitrary number of single-band LULC rasters, one-hot
  encodes each raster, and concatenates the result with the RGB channels to
  produce a `(3 + N × num_classes, H, W)` input tensor.  The training target
  is a hard integer mask.
- Added `LulcInputWindowedDataset` subclass: same output format, but reads
  fixed-size patches on-the-fly from full-scene rasters using
  `rasterio.windows.Window`.  Each CSV row specifies a patch via
  `row_off` / `col_off` / `patch_size` columns.
- One-hot encoding helper `_one_hot_chw` treats `ignore_lulc_index` (default
  `255`) and out-of-range values as "no valid class", producing all-zero vectors.
- Geometric augmentations (flip, rotate, …) are applied consistently to the
  RGB image, the training mask, and all LULC rasters via albumentations
  `additional_targets`; `Normalize` affects only the `image` target.
- Added `LulcInputDatasetConfig` and `LulcInputWindowedDatasetConfig` dataclasses
  in `config_definitions/dataset_config.py` for Hydra integration.
- Added `conf/examples/lulc_input_dataset.yaml` with tile-based and windowed
  config examples.
- Added `website/docs/user-guide/lulc-input-dataset.md` with full documentation,
  CSV format reference, parameter tables, and Python API examples.
- 100% test coverage (19 tests in `tests/test_lulc_input_dataset.py`).

## JSON Raster Remapper + VRT Builder

- Added `build_vrt(raster_paths, output_path, nodata_value)` to
  `tools/raster/tiff_remap.py`: builds a GDAL VRT mosaic from any list of
  co-registered rasters using only `xml.etree.ElementTree` + rasterio (no
  `osgeo.gdal` dependency).  Validates that all inputs share the same CRS,
  pixel resolution, and band count; raises `ValueError` with a descriptive
  message on mismatch.  Source paths inside the VRT are written as relative
  paths when possible, falling back to absolute otherwise.
- Extended `remap_raster_folder_from_json` with `create_vrt=False` and
  `vrt_path=None` keyword arguments.  When `create_vrt=True`, a mosaic VRT
  is built from all successfully remapped rasters after the thread pool
  finishes, using the `nodata_value` from the JSON file.
- Extended `pytorch-smt-tools remap-raster-from-json` CLI with `--build-vrt`
  flag and `--vrt-path` option (folder mode only).

## JSON Raster Remapper

- Added `load_remap_json` to `tools/raster/tiff_remap.py`: loads and validates
  a DsgTools-compatible JSON mapping file (`description`, `nodata_value`,
  `mapping` fields).  Non-integer entries are skipped with a `UserWarning`;
  `nodata_value` defaults to 255 when absent.
- Added `infer_output_dtype`: selects the smallest numpy dtype (uint8 → uint16
  → int16 → int32 → float32) that represents all target values and the nodata
  value.
- Added `remap_raster_windowed`: single-file remap with concurrent windowed I/O.
  Reads are parallelised (one rasterio handle per thread via
  `ThreadPoolExecutor`); writes are serialised with a `threading.Lock`.
  Unmapped pixels become `nodata_value` (DsgTools semantics, unlike the
  existing `remap_raster` which keeps unmapped values unchanged).  Input nodata
  pixels are also forced to `nodata_value` after the mapping loop.
- Added `remap_raster_folder_from_json`: batch version — loads the JSON once
  and processes all matching rasters in a directory tree with file-level thread
  parallelism.
- Exposed as `pytorch-smt-tools remap-raster-from-json` CLI command supporting
  single-file (`--input`/`--output`) and folder (`--input-dir`/`--output-dir`)
  modes in a single command with mutual-exclusivity validation.
- Added `conf/examples/remap_raster_from_json.yaml` with folder-mode example.
- Updated `website/docs/user-guide/raster-tools.md` with full documentation,
  JSON format reference, CLI usage, and Python API examples.
- 100% test coverage (35 tests in `tests/test_tiff_remap.py`).

## GEE LULC Downloader

- Added `pytorch_segmentation_models_trainer/tools/gee/gee_downloader.py` with
  support for downloading MapBiomas, Dynamic World, and ESRI LULC rasters from
  Google Earth Engine for any set of regions.
- Input accepts either a bounding box (`xmin ymin xmax ymax`) or a vector file
  (GeoPackage/GeoJSON); each polygon is downloaded and saved individually, named
  by a configurable attribute.
- Two download modes: `direct` (via `getDownloadURL`, suitable for regions up to
  ~1° × 1°) and `export-drive` (via `Export.image.toDrive` for large areas).
- Downloads run in parallel via `ThreadPoolExecutor` with configurable
  `max_workers`.
- MapBiomas supports 14 regional collections (Brazil default) plus a full asset
  ID override for custom collections.
- Authentication via service account JSON key (recommended for server/CI use,
  readable from `GEE_SERVICE_ACCOUNT_EMAIL` / `GEE_SERVICE_ACCOUNT_KEY_FILE`
  environment variables) or OAuth2 interactive flow as fallback.
- Exposed as `pytorch-smt-tools download-gee-lulc` CLI command.
- 100% test coverage with mocked GEE API calls (no network access required).
- Added `conf/examples/download_gee_lulc.yaml` with usage examples.
- Added `website/docs/user-guide/gee-downloader.md` documentation.

## Test coverage

- Restored 100% test coverage for all modules introduced in the dataset-builder /
  raster-tools / visualization / multiclass-mask merge: `band_combiner.py`,
  `sliding_window_builder.py`, `tile_dataset_builder.py`, `tiff_remap.py`,
  `vrt2tif.py`, `segmentation_vis.py`, and `multiclass_mask_builder.py`.
- Fixed `test_build_mbtiles_multiclass_masks_bounds_pending_futures` which was
  failing with `pandas.errors.LossySetitemError` on Python 3.14 due to an
  implicit int32 → Python int assignment (`[12]` → `np.array([12], dtype=np.int32)`).

## MBTiles multiclass masks

- Added `build-mbtiles-multiclass-masks` tooling for generating multi-class
  GeoTIFF masks from a GeoJSON frame set, a GeoPackage of labeled polygons, and
  an MBTiles reference grid at the source's maximum available zoom.
- Parallelized `build-mbtiles-multiclass-masks` per frame with
  `ThreadPoolExecutor` and added a `tqdm` progress bar so large mask-build jobs
  report progress without changing output structure.
- Switched `build-mbtiles-multiclass-masks` to a streaming job generator with a
  bounded futures window, preventing linear memory growth from prebuilding all
  frame jobs and keeping only a small number of tasks in flight.
- Reduced per-frame allocations inside the multiclass mask worker by writing
  raster outputs in-place and avoiding an extra `np.where` copy for the final
  mask image.
- Declared the multiclass mask GeoTIFF `nodata` tag as `255` so the on-disk
  metadata matches the background value written into empty pixels.
- Removed the `gpd.clip` dependency from the multiclass mask builder and now
  rasterize all intersecting features after repairing invalid geometries with
  `shapely.validation.make_valid`, preventing `TopologyException` crashes on
  self-intersecting or otherwise invalid polygons.
- Added `conf/examples/mbtiles_multiclass_mask_builder.yaml` plus
  `website/docs/user-guide/mbtiles-multiclass-mask-builder.md` so the new
  workflow is documented and runnable through the CLI.

## Dataset Builder

- Added `background_value` to `build_tile_dataset` and the `build-tile-dataset`
  YAML workflow so multi-class masks can use a configurable nodata/background
  index instead of hardcoding `0`. Default is `255`, and `skip_empty_tiles`
  now treats tiles filled with the selected background value as empty.

## Dataset Builder & Raster Tools

- Added `tools/raster/tiff_remap.py` with `remap_raster` (single-file pixel-value remapping)
  and `remap_raster_folder` (recursive directory remapping via `ThreadPoolExecutor`).
  Returns `(output_path, success, error_message)` and `(n_success, n_errors)` respectively.
- Added `tools/raster/vrt2tif.py` with `convert_to_geotiff` (single VRT/raster to tiled
  compressed GeoTIFF) and `convert_folder` (batch conversion matching a glob pattern).
  Preserves band descriptions; supports LZW, DEFLATE, JPEG, NONE compression.
- Added `tools/dataset_builder/band_combiner.py` with `find_file_groups` (intersects
  filenames across N source directories, optionally with a named capture pattern),
  `combine_sources_to_tiff` (concatenates selected bands from multiple sources), and
  `combine_all` (parallel batch combiner using `ThreadPoolExecutor`).
- Added `tools/dataset_builder/tile_dataset_builder.py` with `compute_tile_windows`
  (fixed-size window generator with edge adjustment) and `build_tile_dataset`
  (rasterizes GeoPackage/vector polygon masks onto each tile, parallelised per image,
  saves `dataset.csv` and optionally a full-resolution `mask_full.tif`).
- Added `tools/dataset_builder/sliding_window_builder.py` with `compute_sliding_windows`
  and `build_sliding_window_dataset` (crops existing image/mask CSV pairs into
  sliding-window patches; preserves geo-referencing; supports class remapping and
  directory-segment blacklist).
- Added `tools/visualization/segmentation_vis.py` with `colorize_mask`, `prepare_image_for_display`,
  and `create_segmentation_grid` (multi-column GT vs. prediction comparison figure with
  optional class legend, best/worst/random sample selection, and reprojection alignment).
- Parallelized `create_segmentation_grid` raster loading with `ThreadPoolExecutor` so
  image, GT, and prediction tiles for each sampled row are loaded concurrently before
  rendering the comparison grid.
- Added 6 new CLI commands to `pytorch-smt-tools`:
  - `combine-bands` — multi-directory band combiner
  - `build-tile-dataset` — tile dataset from YAML config
  - `build-sliding-window-dataset` — patch generator from image/mask CSV
  - `remap-mask-classes` — pixel class remapper across directory tree
  - `convert-to-tiff` — batch VRT→GeoTIFF converter
  - `visualize-predictions` — segmentation comparison grid figure
- Added YAML config examples: `conf/examples/build_tile_dataset.yaml`,
  `conf/examples/build_sliding_window_dataset.yaml`, `conf/examples/remap_mask_classes.yaml`.
- Added user documentation: `website/docs/user-guide/dataset-builder.md`,
  `website/docs/user-guide/raster-tools.md`,
  `website/docs/user-guide/segmentation-visualization.md`.

## MBTiles tools

- Added `scan-mask-colors` CLI command (`pytorch-smt-tools scan-mask-colors MASK_PATH`)
  that scans a mask raster for every unique RGB triplet using parallel windowed reads
  (`ThreadPoolExecutor` + rasterio, tqdm progress bar) and prints a ready-to-paste
  `color_map` JSON for `MBTilesPolygonDataset`.  `(0,0,0)` is automatically assigned
  class 0 (background); all other colours are assigned 1, 2, 3 … in sorted order.
  Supports `--bands`, `--window-size`, `--workers`, `--output` options.
- Added `tools/mbtiles/scan_unique_colors.py` with the underlying
  `scan_unique_colors`, `build_color_map`, and `scan_and_report` functions.
- Fixed OOM crashes on large MBTiles: `scan_unique_colors` now queries the
  SQLite `tiles` table (via `_get_mbtiles_tile_windows`) to build 256×256
  tile-aligned windows for **only the tiles that exist** in the database,
  skipping empty/nodata areas of the raster bbox entirely.  Non-MBTiles
  sources fall back to the previous grid scan.
- Fixed unbounded memory growth in `scan_unique_colors`: task submission is
  now **bounded** — at most `2 × workers` futures are in flight simultaneously
  (chunked `islice` loop), preventing all windows from queuing at once
  regardless of raster size.
- Reduced peak memory per window in `_unique_colors_in_window` by ~40%:
  the R/G/B-to-uint32 packing now uses in-place operations (`*=`, `+=`, `del`)
  so at most two H×W uint32 arrays exist simultaneously instead of four.

## MBTiles Polygon Dataset

- Added `MBTilesPolygonDataset` for training segmentation models from paired
  image and mask MBTiles rasters (read via rasterio at native/maximum
  resolution) filtered by vector polygon regions.
- Sliding-window patches are generated over the image raster and filtered so
  that only patches **fully contained** within the input polygon union are
  indexed — border-touching patches are excluded to eliminate partial-label
  noise at annotation edges.
- Mask rasters (RGB/RGBA color-coded) are warped onto each image-window grid
  via WarpedVRT so that image and mask are always spatially aligned regardless
  of original projections.
- Added RGB/RGBA color-map decoding: the `color_map` parameter maps each
  `[R, G, B]` triplet to an integer class index; unmatched pixels default to
  class `0`.  When `color_map` is `None`, the first mask band is used directly
  as integer class indices.
- Replaced the global grid scan in `_build_window_index` with a
  **polygon-first** approach: for each polygon only the stride-aligned
  positions inside its pixel bounding box are visited, reducing index-build
  time from O(raster area) to O(sum of polygon areas).
- Added `index_build_workers` parameter to parallelize per-polygon index
  building via `ThreadPoolExecutor`; defaults to `min(n_polygons, cpu_count)`.
  Threading is safe because all threads complete inside `__init__` before any
  DataLoader workers are spawned.  Containment checks against individual
  polygon geometries (not the global union) — windows spanning multiple
  polygons are excluded, which is the conservative correct behavior.
  Results across polygons are deduplicated and sorted in row-major order for
  deterministic output.
- Added support for `MultiPolygon` geometries in region files.
- Added optional CSV/Parquet `window_index_cache` to skip the polygon-
  containment pass on repeated training runs.
- Added `conf/examples/mbtiles_polygon_dataset.yaml` with a complete train/val
  YAML example.
- Added user documentation at
  `website/docs/user-guide/mbtiles-polygon-dataset.md`.

## AlphaEarth Foundation (AEF) Embedding Resampling

- Added local AEF embedding utilities for NoData masking, dequantization,
  quantization, vector validity checks, L2 normalization, vector-sum
  downsampling, and nearest-neighbor upsampling without adding `aef-loader` as
  a core dependency.
- Fixed AEF NoData handling in soft-label preprocessing: raw `int8` value `-128`
  is now converted to `NaN` before aggregation so invalid pixels are not treated
  as negative embedding components.
- Added `--aef-resampling {auto,aggregate,nearest,none}` to `build-soft-labels`.
  The default `auto` mode uses vector-sum aggregation when image pixels are
  coarser than AEF and nearest-neighbor assignment when image pixels are finer.
- Added optional aligned AEF export via `--save-aef-aligned` and
  `--aef-aligned-dtype {int8,float32}`. Saved rasters are written to
  `output_dir/aef_aligned/{tile_id}.tif`, and manifests include
  `aligned_aef_path` when export is enabled.
- Updated per-pixel `w_embed` centroid computation to ignore invalid or
  zero-norm embedding vectors and return finite confidence maps.
- Added user documentation for local AEF embedding conversion, downsampling,
  upsampling, and CLI usage in `website/docs/user-guide/aef-embeddings.md`, and
  linked it from the soft-label training guide.

## Documentation deployment

- Fixed Docusaurus MDX parsing in the soft-label training guide by replacing
  Kramdown-style heading anchors with Docusaurus-generated heading links.
- Fixed a broken Classic ML documentation link to the Random Forest example
  configuration.

## MBTiles QA Export

- Added `export-mbtiles-mask-aligned` tooling to export imagery from MBTiles
  or any rasterio-readable source onto GeoTIFF mask grids, including paired
  image/mask rasters, overlay PNG previews, and a manifest CSV for visual
  alignment validation before training.
- Added `MBTilesMaskWindowedDataset` for training segmentation models directly
  from MBTiles imagery and GeoTIFF masks, using each mask window as the
  reference grid for source-image reprojection.
- Added optional CSV/Parquet window-index caching to
  `MBTilesMaskWindowedDataset` so repeated training runs can skip mask scanning
  and sliding-window index construction.

## AlphaEarth Foundation Embedding Downloads

- Added `--source sourcecoop` to `download-aef-embeddings`, using the public
  Source Cooperative AEF STAC GeoParquet index to select intersecting annual
  COGs and save cropped 64-band per-pixel GeoTIFF embeddings for each tile.
- Added Source Cooperative year selection from `--year`, a per-row `year`
  column, or the first year found in `image_path`, avoiding full HuggingFace
  dataset downloads when only regional AEF crops are needed.
- Documented the Source Cooperative download workflow in the AEF and soft-label
  guides, and added `conf/examples/soft_label_aef_sourcecoop.yaml`.

## Soft-Label: optional border-distance component in W_conf

Made the border-distance mitigation contribution to W_conf optional, allowing
the user to replicate the original paper formula or demonstrate their own
contribution.

- **`compute_w_conf`** gains a `use_border: bool = True` parameter:
  - `use_border=True` (default): original behaviour —
    `W_conf = alpha·w_entropy + (1-alpha-beta)·w_border + beta·w_embed`;
    constraint `alpha + beta <= 1.0` is enforced.
  - `use_border=False` (original paper): border component is skipped;
    `W_conf = (alpha·w_entropy + beta·w_embed) / (alpha + beta_eff)`,
    where `beta_eff = beta` when `w_embed` is provided. The `alpha + beta`
    constraint is relaxed — only their sum must be positive.
- **`process_tile`** and **`run`** thread `use_border` through to
  `compute_w_conf`.
- **`build-soft-labels` CLI command** and `scripts/build_soft_labels.py` shim
  expose a `--no-border` flag for command-line use.
- 8 new tests added (100% coverage maintained on `build_soft_labels.py`).

## Soft-Label Preprocessing Tools — CLI integration

Moved preprocessing scripts from `scripts/` (outside the package) into
`pytorch_segmentation_models_trainer/tools/soft_labels/`, making them
installable, importable, and testable as proper package modules.

- **`tools/soft_labels/build_soft_labels.py`**: all P_soft/W_conf raster
  building logic now lives here; `run()` is the orchestration entry point.
- **`tools/soft_labels/download_aef_embeddings.py`**: AEF embedding download
  (GCS and HuggingFace modes) moved here; `run()` handles routing.
- **`tools/soft_labels/generate_training_csv.py`**: manifest → train/val/test
  CSV split logic moved here; `split_dataframe()` is independently testable.
- Three new Click subcommands registered in `tools/cli.py`:
  `build-soft-labels`, `download-aef-embeddings`, `generate-training-csv`.
- `scripts/*.py` reduced to thin backward-compatible shims that delegate to
  the package modules.
- Tests updated to import from the new package paths; 100% coverage on all
  three new modules (124 tests).
- `tests/test_generate_training_csv.py` added (was previously untested).

## Curriculum-Guided Co-Teaching (Xiao et al. 2026, eq. 6-11)

Full implementation of the noise-aware co-teaching framework from the paper,
combining confidence-guided curriculum masking, class-balanced symmetric
co-teaching, and optional neighbourhood feature regularization.

- **`CurriculumScheduler`** (`custom_losses/co_teaching_loss.py`): stateless
  helper that computes the per-epoch retention rate
  `P_e = min(P_start + (e/E_warm)*(P_end-P_start), P_end)` and derives a
  binary mask `M_curr = I(W_conf > τ)` where `τ = Percentile(W_conf, 1-P_e)`.
  Also exposes `forget_rate(epoch)` that ramps linearly 0 → 0.3 over `E_warm`.

- **`CoTeachingLoss`** (`custom_losses/co_teaching_loss.py`): dual-path loss
  that transparently handles both training (dict pred with `logits_a`/`logits_b`)
  and validation (single logits tensor, falls back to standard soft CE):
  - **Training path** (eq. 8-11): applies curriculum mask, performs
    class-balanced pixel selection per branch, and computes cross-update losses
    `loss_A = Σ_{J_B} W_conf·CE^A` and `loss_B = Σ_{J_A} W_conf·CE^B`.
  - **Neighbourhood regularization** (`compute_neighborhood_reg`): optional
    `L_reg = Σ_i Σ_{j∈N(i)} max(0,S_ij)·KL(p_i||p_j)` where S_ij is cosine
    similarity between input features in the 3×3 spatial neighbourhood;
    controlled by `lambda_reg` (set to 0 to disable).
  - `current_epoch` attribute synced from `CoTeachingModel.training_step` so
    the curriculum state advances with training.

- **`CoTeachingModel`** (`model_loader/co_teaching_model.py`): dual-branch
  `SoftLightningModule` with manual optimization:
  - Maintains `self.model` (fθA) and `self.model_b` (fθB) with independent
    parameter initialization.
  - `forward()` always routes through fθA for val/test compatibility.
  - `training_step()` performs the full eq. 11 cross-update: forward both
    branches, compute curriculum mask and class-balanced J_A/J_B selection,
    then do independent `manual_backward` + `optimizer.step` calls so each
    branch's gradient is isolated.
  - `configure_optimizers()` returns two optimizers (one per branch, same
    config from `cfg.optimizer`) with empty scheduler list.
  - Inherits all `SoftLabelModel` / `Model` behaviour for val/test steps,
    metrics, logging, and data loading.

- **`conf/examples/co_teaching_unet.yaml`**: complete Hydra experiment config
  for co-teaching UNet training.

- **User documentation** added at `website/docs/user-guide/co-teaching.md`
  covering theory, configuration, API reference, and hyperparameter guidance.

## Soft-Label Training Pipeline

Full implementation of probabilistic soft-label training following Xiao et al.
(2026, JSTARS) — supports P_soft labels derived from multi-source LULC consensus
plus optional per-pixel W_conf confidence weighting.

- **`SoftLabelDataset`** (`dataset_loader/soft_label_dataset.py`): reads per-tile
  P_soft and W_conf GeoTIFF rasters, applies geometric augmentations consistently
  across image/P_soft/W_conf via `albumentations.Compose(additional_targets=...)`,
  and returns `batch["mask"]` as a dict so both tensors reach the loss function.

- **`SoftLabelWeightedCELoss`** (`custom_losses/soft_label_loss.py`): pixel-wise
  soft cross-entropy `L(i) = W_conf(i) · [-Σ_c P(i,c) · log(pred(i,c))]`;
  supports dict or plain-tensor ground-truth, and dict `pred_batch` (FrameField path).
  W_conf=ones reduces exactly to standard soft cross-entropy; W_conf=zeros gives zero loss.

- **`SoftLabelModel`** (`model_loader/soft_label_model.py`): subclass of `Model`
  that unwraps the dict mask in `_shared_step` and re-wraps it in `_compute_loss`
  so W_conf is forwarded to the loss without modifying `model.py`.

- **`SoftLabelWeightedCELossConfig`** added to `config_definitions/loss_config_definition.py`.

- **`SoftLabelDatasetConfig`** added to `config_definitions/dataset_config.py`.

- **`conf/examples/soft_label_unet.yaml`**: complete Hydra experiment config for
  soft-label UNet training with SoftLabelModel, SoftLabelDataset and SoftLabelWeightedCELoss.

- **`scripts/build_soft_labels.py`**: preprocessing script that computes P_soft
  (temporally-weighted voting) and W_conf (α·w_entropy + (1-α)·w_border) from M
  source LULC rasters and writes GeoTIFF outputs with a manifest CSV.

- **`scripts/generate_training_csv.py`**: train/val/test split generator that
  maps the soft-label manifest to CSV files consumable by SoftLabelDataset.

- **User documentation** added at `website/docs/user-guide/soft-label-training.md`
  covering the full pipeline from data preparation to training configuration and
  API reference.

- **`SoftLabelWindowedDataset`** (`dataset_loader/soft_label_windowed_dataset.py`):
  subclass of `SoftLabelDataset` that reads fixed-size patches from full-scene
  rasters using `rasterio.windows.Window` (row_off, col_off, patch_size columns).
  Enables training without pre-cutting tiles; P_soft and W_conf windows are read
  on-the-fly and augmented consistently via the same `additional_targets` pipeline.

- **`SoftLabelWindowedDatasetConfig`** added to `config_definitions/dataset_config.py`.

- **`build_soft_labels.py` reprojection fix**: all LULC source rasters are now
  reprojected to the image pixel grid before computing P_soft/W_conf, using
  `rasterio.warp.reproject` with nearest-neighbour resampling. The `image_path`
  column is now required in the sources CSV and is the spatial reference for all outputs.

## AlphaEarth Foundation (AEF) Embedding Integration

Extended W_conf computation with a third component `w_embed` derived from
AlphaEarth Foundation dense embeddings. The extended formula is:

```
W_conf = alpha * w_entropy + beta * w_embed + (1 - alpha - beta) * w_border
```

- **`compute_w_embed`** (`scripts/build_soft_labels.py`): computes per-pixel
  cosine similarity weight in two modes:
  - **GCS per-pixel** (embedding shape `(H, W, D)`): within-tile class centroids
    derived from P_soft argmax; per-pixel similarity mapped to [0, 1] via
    `(cosine + 1) / 2`.
  - **HF patch-level** (embedding shape `(D,)`): cross-tile class centroids
    provided externally; scalar similarity broadcast to all pixels.

- **`aggregate_aef_to_image_grid`** (`scripts/build_soft_labels.py`):
  implements the official Google AEF aggregation pipeline:
  1. Dequantise — ``sign(v) * (v / 127.5)^2`` per band
  2. Element-wise vector sum to target grid via ``Resampling.sum``
  3. L2 normalise per pixel
  Standard spatial resampling (nearest-neighbour, bilinear, average) is invalid
  for AEF embeddings because pixel-level interpolation produces off-manifold
  synthetic vectors that corrupt cosine similarities (per the official AEF-on-GCS
  documentation).  Only downscaling is supported; upscaling raises ``ValueError``.
  ``process_tile`` catches that error and falls back to the entropy + border
  W_conf formula.

- **`load_aef_embedding`** (`scripts/build_soft_labels.py`): loads per-pixel
  GeoTIFF (GCS) or patch `.npy` (HF); accepts optional `dst_*` parameters to
  trigger automatic reprojection to the image grid.

- **`_compute_hf_class_centroids`** (`scripts/build_soft_labels.py`): two-pass
  helper that aggregates HF patch embeddings by dominant class and returns
  `(C, D)` cross-tile centroids.

- **`process_tile` extended**: accepts `aef_dir`, `aef_source`, `beta`, and
  `class_centroids`; computes `w_embed` and blends it into W_conf when
  `aef_dir` is set and `beta > 0`.

- **`build_soft_labels.py` CLI extended** with `--aef-embeddings-dir`,
  `--aef-source {gcs,hf}`, and `--beta` flags.

- **`scripts/download_aef_embeddings.py`** (new): standalone script to download
  AEF embeddings before the build step.
  - `--source gcs`: downloads per-pixel GeoTIFFs from GCS via `gsutil cp`;
    reads `gcs_paths_csv` with `tile_id`, `gcs_uri` columns; skips existing files.
  - `--source hf`: queries `Major-TOM/Core-AlphaEarth-Embeddings` on HuggingFace
    by geographic proximity of tile centre to grid cell centre; saves `{tile_id}.npy`;
    requires `pip install datasets`.

- **`patch_size` and `stride` flags** (`build_soft_labels.py`): `--patch-size`
  and `--stride` expand the tile manifest into a patch-level CSV for
  `SoftLabelWindowedDataset`, enabling large-tile training without pre-cutting.

- **User documentation** updated (`website/docs/user-guide/soft-label-training.md`):
  new sections for AEF download (GCS and HF modes), alignment explanation,
  extended formula, CLI reference, `SoftLabelWindowedDataset` YAML examples,
  and updated experiment variants table (E3–E5).

- **Tests**: added `tests/test_download_aef_embeddings.py` (22 tests) and extended
  `tests/test_build_soft_labels.py` with `TestReprojectAefToImageGrid` (3 tests),
  `TestLoadAefEmbedding` (7 tests), `TestComputeWEmbed` (9 tests),
  `TestComputeWConfWithEmbed` (5 tests), `TestComputeHfClassCentroids` (3 tests),
  `TestProcessTileWithAEF` (2 tests), and `TestGeneratePatchRows` /
  `TestExpandManifestToPatches` (15 tests).

## Tests: 100 % coverage on all new components

`tests/test_soft_label_loss.py` (19 tests),
`tests/test_soft_label_dataset.py` (23 tests),
`tests/test_soft_label_model.py` (9 tests),
`tests/test_soft_label_windowed_dataset.py` (27 tests),
`tests/test_build_soft_labels.py` (53 tests),
`tests/test_download_aef_embeddings.py` (22 tests).

## Test coverage

- Expanded the `tools` test suite to cover inference processors, evaluation utilities,
  polygonization helpers, DDOQ VAE distillation, raster/data handlers, plotting, and
  aggregation edge cases needed for 100% `tools` coverage.
- Expanded coverage for `fine_tuning`, `custom_losses`, and smaller `dataset_loader`
  modules with tests for fine-tuning strategies, fine-tuning config dataclasses,
  EDL losses, loss-builder fallback paths, DDOQ distilled datasets, and
  `EmbeddingDataset` file/geometry parsing branches.
- Removed an unreachable duplicate `_evaluate_all_experiments_sequential` implementation
  from the evaluation pipeline so coverage reflects executable code only.

## Config examples

- Moved `classic_ml_random_forest.yaml`, `kfold_segmentation.yaml`,
  `iterable_windowed_image_autoencoder.yaml`, and `windowed_image_autoencoder.yaml`
  from the project root `conf/examples/` to `pytorch_segmentation_models_trainer/conf/examples/`
  where all Hydra example configs should live.

## CI

- Restored `[gpu-ml]` optional extras in `pyproject.toml` (`cupy-cuda12x`, `cucim-cu12`,
  `cuml-cu12`, `pydensecrf`, `pygco`) so users can install GPU packages via
  `pip install pkg[gpu-ml]`; all packages are fully mocked in the test suite.
- Added `constraint-dependencies` pinning gpu-ml packages to versions with pre-built wheels
  (`cuml-cu12==26.4.0`, `cupy-cuda12x==14.0.1`) or stub metadata
  (`cucim-cu12==26.4.0`, `pydensecrf==1.0rc3`, `pygco==0.0.1`) so `uv lock` can resolve them
  without CUDA hardware.
- Added `[[tool.uv.dependency-metadata]]` stubs for `cucim-cu12`, `pydensecrf`, and `pygco`
  (source-only packages that cannot be compiled in CI) so uv treats them as already-resolved.
- Added `--frozen` flag to all `uv sync` calls in CI (`build`, `test-transformers`, `test-gpu-ml`
  jobs) so the existing `uv.lock` is used as-is without re-resolution.

## Web Config Builder — Experiments Runner & New Losses

- Added `ExperimentsRunnerSection` component (`web/src/components/ExperimentsRunnerSection.jsx`)
  for configuring `experiments_runner` YAML blocks: output directory, explicit seeds list or
  random `n_runs`, `save_summary`, and `resume` flags.
- Added `ExperimentsRunnerPage` (`web/src/pages/ExperimentsRunnerPage.jsx`) — a full
  `mode: run-experiments` config page reusing all training sections plus `ExperimentsRunnerSection`.
- Wired the new page into `App.jsx` as a third "Experiments Runner" navigation tab.
- Extended `LossSection` with five new segmentation losses:
  `WeightedDiceSCELoss`, `WeightedLovaszSCELoss`, `WeightedJMLSCELoss`,
  `WeightedJMLSCEGCBLLoss`, and the existing ones now include full parameter panels.
- Fixed label accessibility (`htmlFor`/`id`) throughout `LossSection` and
  `ExperimentsRunnerSection` for screen-reader and test correctness.

## Web Config Builder — Test Infrastructure

- Set up Vitest 3 + React Testing Library (`@testing-library/react`, `@testing-library/user-event`,
  `@testing-library/jest-dom`, `jsdom`) as the test framework for `web/`.
- Added test scripts (`npm test`, `npm run test:coverage`) to `web/package.json`.
- Added Vitest config block to `web/vite.config.js` (jsdom environment, coverage via v8).
- Wrote 56 frontend tests across four suites:
  - `LossSection.test.jsx` — LOSS_DEFAULTS exports, per-loss-type rendering, and user interactions.
  - `ExperimentsRunnerSection.test.jsx` — seeds/n_runs toggle, text parsing, checkbox state.
  - `ExperimentsRunnerPage.test.jsx` — mode badge, section headings, YAML preview contents.
  - `App.test.jsx` — tab navigation including the new Experiments Runner tab.
- Added `test-web` CI job to `.github/workflows/python-app.yml` that installs Node 20,
  runs `npm ci`, and executes `npm test` on every push/PR.

## Loss Config Definitions

- Added five new Hydra dataclass configs to `config_definitions/loss_config_definition.py`:
  `WeightedDiceCrossEntropyLossConfig`, `WeightedDiceSCELossConfig`,
  `WeightedLovaszSCELossConfig`, `WeightedJMLSCELossConfig`, `WeightedJMLSCEGCBLLossConfig`.
  All registered in Hydra ConfigStore under the `loss` group.
- Added 17 new tests in `tests/test_loss_config_definition.py` covering defaults, MISSING
  `num_classes` validation, field overrides, and YAML roundtrip for all five new configs.

## Classic ML GPU Pipeline

- Added `pytorch_segmentation_models_trainer/classic_ml/` subpackage providing a
  complete GPU-accelerated classic ML segmentation pipeline that falls back
  transparently to CPU when NVIDIA hardware is unavailable.
- **Feature Engineering** (`classic_ml/feature_engineering.py`):
  - `GaborFilterExtractor` — Gabor filter bank at configurable frequencies and
    orientations; uses `cucim.skimage.filters.gabor` on GPU arrays and
    `skimage.filters.gabor` on CPU.
  - `GradientExtractor` — horizontal/vertical Sobel gradients and magnitude via
    `cucim` or `skimage`.
  - `MultiscaleExtractor` — Gaussian pyramid at configurable sigmas.
  - `FeatureEngineeringPipeline` — composes extractors, returns ``(H*W, n_features)``
    feature matrices.  All extractors accept ``numpy`` or ``cupy`` arrays and always
    return ``numpy`` arrays.  GPU dispatch uses `cupy.get_array_module()`.
- **Estimators** (`classic_ml/estimators.py`):
  - `GPUAcceleratedRandomForest`, `GPUAcceleratedSVM`, `GPUAcceleratedKMeans` —
    thin wrappers around `sklearn` estimators exposing `.fit()`, `.predict()`,
    `.predict_proba()`.  `KMeans.predict_proba()` returns inverse-distance soft
    assignments.
  - `enable_gpu_acceleration()` — explicit opt-in function that calls
    `cuml.accel.install()` to patch sklearn globally with RAPIDS cuml backends.
    Not called at import time to avoid unexpected side-effects on existing sklearn
    code (k-fold splitter, clustering metrics, etc.).
- **Post-processing** (`classic_ml/postprocessing.py`):
  - `DenseCRFPostprocessor` — fully-connected Dense CRF via `pydensecrf` with
    bilateral appearance and Gaussian smoothness pairwise terms.  Raises
    `ImportError` at instantiation if `pydensecrf` is absent.
  - `GraphCutsPostprocessor` — Min-Cut/Max-Flow energy minimisation via `pygco`
    with image-gradient edge weights.  Raises `ImportError` at instantiation if
    `pygco` is absent.
  - `PostprocessingPipeline` — chains postprocessors; each receives the original
    probability map; returns the last postprocessor's output.
- **Orchestrator** (`classic_ml/orchestrator.py`):
  - `ClassicMLOrchestrator` — plain Python class (not `pl.LightningModule`) that
    glues feature pipeline + classifier + optional postprocessor.  Exposes
    `.fit(images, masks)`, `.predict(image, return_probabilities)`, `.save()`, and
    `.load()` (pickle-based).
- **Tensor utilities** (`utils/tensor_conversion.py`):
  - `tensor_to_numpy`, `numpy_to_tensor`, `tensor_to_cupy` (zero-copy),
    `cupy_to_tensor` (zero-copy), `ensure_numpy` — work across numpy / PyTorch /
    CuPy array types.
- **Hydra configs** (`config_definitions/classic_ml_config.py`): dataclasses for
  all new classes registered in the Hydra ConfigStore under the
  `classic_ml/` group hierarchy.
- **Example YAML** (`conf/examples/classic_ml_random_forest.yaml`): end-to-end
  Random Forest pipeline with Gabor + gradient + multi-scale features and Dense
  CRF post-processing.
- **Optional extras** (`pyproject.toml`): new `[gpu-ml]` extras group listing
  `cupy-cuda12x`, `cucim-cu12`, `cuml-cu12`, `pydensecrf`, and `pygco`.

## K-Fold Cross-Validation

- Added `SpatialKFoldSplitter` in `utils/spatial_kfold.py` with two strategies:
  - `"by_image"`: Group K-Fold via `sklearn.model_selection.GroupKFold` grouping all patches
    by their source image (`group_col`). Completely eliminates data leakage from overlapping
    patches across folds when `stride < patch_size`.
  - `"by_spatial_region"`: Divides image height into `n_splits` horizontal bands with an
    optional `buffer_px` exclusion zone around each boundary. Patches whose footprint
    intersects the buffer are dropped from both train and val, reducing spatial
    autocorrelation at fold boundaries. Recommended `buffer_px >= patch_size` for zero
    pixel overlap, `>= 2 × patch_size` for further autocorrelation reduction.
- Added `KFoldConfig` dataclass in `config_definitions/kfold_config.py`, registered in the
  Hydra ConfigStore under `group="kfold"`. Added `kfold: Optional[Any] = None` field to
  `ExperimentsRunnerConfig`.
- `ExperimentsRunner` extended with k-fold mode: when `experiments_runner.kfold` is present,
  the runner iterates `seed × fold` (e.g., 5 folds × 3 seeds = 15 runs). Fold CSVs are
  generated once via `SpatialKFoldSplitter.generate_and_save_folds` and reused across seeds.
  `train_dataset.input_csv_path` and `val_dataset.input_csv_path` are overridden
  automatically per fold. Output directories use `fold_XX_seedYYY` naming. `summary.csv`
  gains a `fold_idx` column. Resume (`resume: true`) skips completed fold-seed combinations
  using the existing `runner_state.json` mechanism.
- Added `RunResult.fold_idx: Optional[int] = None` field (backward-compatible with existing
  state files that do not contain this key).
- Added `conf/examples/kfold_segmentation.yaml` with an annotated end-to-end 5-fold example.
- Added user documentation at `website/docs/user-guide/kfold.md` covering motivation, both
  split strategies, buffer zone configuration, multi-seed usage, output structure, and a
  full parameter reference.

## [1.3.0] - 2026-05-18

## Dataset Distillation

- Added VAE-backed DDOQ image distillation (`tools/dataset_distillation/vae_ddoq_distillation.py`) that loads a trained VAE checkpoint, extracts embeddings for all configured input images, reuses `KMeansClusteringTool` for Mini-Batch K-Means, decodes one cluster center per distilled image, and writes both `embeddings.parquet` (source image path, embedding, cluster id) and `distilled_images.parquet` (distilled image path, cluster id, center embedding, DDOQ weight).
- Added `pytorch-smt-tools ddoq-vae` and Hydra mode `ddoq-vae-distill` so the VAE DDOQ pipeline can run either as a tool command or from YAML configuration. Added `conf/examples/ddoq_vae_distillation.yaml`.
- Extended `KMeansClusteringTool` with `predict()` and exact label-based Voronoi weight calculation, so DDOQ weights can be tied to the full input-image cluster assignments instead of only Mini-Batch K-Means internal update counts.

## CLI Tools

- Novo subcomando `pytorch-smt-tools export-tb-images`: exporta imagens de event files do TensorBoard para PNG sem necessidade do pacote `tensorboard`. Usa os protos do `tensorboardX` (já dependência do projeto) para parsear TFRecords. Suporta filtro por tag (`--tags`) e por step/epoch (`--steps`, aceita inteiros, ranges e combinações: `"0-10,20"`). `--list-tags` lista todas as tags disponíveis no diretório de logs. Destinado ao workflow de treinar com `delete_after_log=True` (sem acúmulo de PNGs) e exportar seletivamente apenas as imagens de interesse após análise no TensorBoard.

## Training

- `FinalMetricsCallback` agora é injetado automaticamente em todo treinamento via `train.py`, sem necessidade de declaração manual no YAML. Para suprimir, adicionar `add_final_metrics_callback: false` na config. Se o usuário já declarou `FinalMetricsCallback` no campo `callbacks`, nenhuma duplicata é criada. Campo `add_final_metrics_callback: bool = True` adicionado ao dataclass `TrainConfig`.

## Image Callbacks

- Added `delete_after_log: bool = False` parameter to `ImageSegmentationResultCallback` (e todas as subclasses via herança) e `EnhancedImageSegmentationResultCallback`. Quando `True`, o arquivo PNG salvo em `image_logs/` é deletado imediatamente após o envio ao TensorBoard, reduzindo uso de disco em experimentos longos. Padrão `False` mantém comportamento anterior.
- Added `use_basename_as_title: bool = False` option to all image callbacks (`ImageSegmentationResultCallback`, `EnhancedImageSegmentationResultCallback`, `FrameFieldResultCallback`, `FrameFieldOverlayedResultCallback`, `ObjectDetectionResultCallback`, `PolygonRNNResultCallback`, `ModPolyMapperResultCallback`, `AutoencoderResultCallback`). When `True`, plot titles and TensorBoard tags use only the file stem (e.g. `tile_001` instead of `/data/images/tile_001.tif`), making TensorBoard runs easier to read and compare when images come from deeply nested directories. Access via `_get_title(path)` helper on each class.

## Autoencoder Clustering Losses

- Added `DECSoftAssignmentLoss` (`custom_losses/autoencoder_clustering_losses.py`): soft-assignment KL loss (DEC, Xie et al. ICML 2016) that pushes the encoder toward confident, well-separated cluster assignments via a Student-t kernel and a sharpened target distribution P. Includes `initialize_centers` for K-Means warm-start.
- Added `CenterLoss`: intra-cluster compactness loss (Wen et al. ECCV 2016) that minimises the mean squared distance from each embedding to its nearest cluster center, with a configurable `lambda_center` weight.
- Added `ClusteringAwareVAELoss`: composite VAE loss combining reconstruction, KL, DEC, and center losses in a single module (`L = L_recon + β·L_KL + γ·L_DEC + δ·L_center`). Owns a single shared `cluster_centers` parameter to avoid duplicate optimizer updates. Provides `initialize_centers_from_embeddings` for Phase-2 DCEC-style fine-tuning: pre-train with MSE-only (Phase 1) then fine-tune with this loss to maintain PSNR while improving latent cluster structure. Supports both flat `(B, D)` and spatial `(B, C, H, W)` latents via `latent_reduction`.
- Added `conf/examples/autoencoder_clustering_phase2.yaml` with recommended hyperparameters for Phase-2 training.
- Added user documentation at `website/docs/user-guide/autoencoder_clustering_losses.md` with training protocol and metric monitoring guide.
- Added `ClusterCentersWarmStartCallback` (`custom_callbacks/cluster_centers_warm_start_callback.py`): runs once at `on_train_start`, iterates the training dataloader, collects latent embeddings (`mu` or `z`), fits K-Means, and initialises `ClusteringAwareVAELoss.cluster_centers` before the first training epoch. No-op if `pl_module.loss_function` is not a `ClusteringAwareVAELoss`. Supports flat and spatial latents. Added corresponding `ClusterCentersWarmStartCallbackConfig` dataclass registered in Hydra ConfigStore under `callbacks/cluster_centers_warm_start`.

## Training Callbacks

- Added `PatienceWarmupCallback` (`custom_callbacks/training_callbacks.py`): freezes the encoder at `on_fit_start` and unfreezes it when a monitored metric stops improving for `patience` consecutive validation epochs. Works like `EarlyStopping` but for encoder unfreezing — eliminates the need to guess a fixed `warmup_epochs` value. Supports `mode="min"` (loss) or `mode="max"` (e.g. silhouette), `min_delta` threshold, and `min_epochs` guard. Calls `pl_module.set_encoder_trainable` so compatible with `Model` and `VariationalAutoencoderModel`. Added `PatienceWarmupCallbackConfig` dataclass registered in Hydra ConfigStore under `callbacks/patience_warmup`.

## CI / Coverage

- Fixed `.codecov.yml` by moving `after_n_builds` under `codecov.notify`, matching Codecov's current schema so repository YAML validation succeeds.
- Added focused coverage tests so `model_loader/domain_adaptation_model.py`, `model_loader/variational_autoencoder_model.py`, `custom_models/moe_layers.py`, `custom_models/transformer_adapters.py`, and `custom_models/upernet_moe.py` report 100% line coverage in the fast unit suite.
- Added focused utility coverage tests so `config_utils.py`, `custom_models/utils.py`, and every module under `utils/` report 100% line coverage without running slow network/checkpoint tests.

## Bug fixes

- Fixed Shapely 2 compatibility in polygon utilities by iterating over `.geoms` for `GeometryCollection`/`MultiPolygon`, preserving existing Shapely polygons in plotting/path helpers, and using coordinate arrays when building matplotlib polygon paths.
- Fixed `compute_polygon_contour_measures` passing `metric_name` to `compute_contour_measure` by accepting the parameter for compatibility with the public call signature.

## Autoencoder Latent Metrics

- Added `AutoencoderLatentClusteringCallback` for validation/test epoch diagnostics of autoencoder encoder spaces. It reuses the framework's PyTorch `MiniBatchKMeans` backend and TorchMetrics clustering functions so embeddings, cluster labels, and scores stay on GPU when training uses GPU.
- `GenericAutoencoder` now exposes `encode(x)` and reuses it in `forward()`, allowing deterministic autoencoders to report latent metrics without duplicating encoder logic.
- Autoencoder latent clustering is configured through `callbacks:` instead of a model-specific top-level `latent_metrics` block, keeping diagnostic orchestration out of `AutoencoderModel` and `VariationalAutoencoderModel`. The callback accumulates validation/test latents, logs Calinski-Harabasz and Davies-Bouldin by default, optionally logs Dunn and PyTorch Silhouette, and logs ARI/NMI when a configured batch label key is available. VAEs use posterior `mu` by default, with `vae_latent: z` available for sampled latents.
- Added `AutoencoderLatentClusteringCallbackConfig`, user documentation, `conf/examples/autoencoder_latent_clustering.yaml`, and focused tests covering device preservation, spatial latent reduction, optional supervised labels, existing `MiniBatchKMeans` reuse, CUDA execution, and callback integration.

## Sliding-Window Full-Image Test Evaluation

- Added `SlidingWindowCore` (`tools/inference/sliding_window.py`): pure tensor-in / tensor-out sliding-window inference engine using `pytorch_toolbelt` `ImageSlicer`/`TileMerger`. Supports three tile blending modes (`mean`, `pyramid`, `gaussian`), TTA with all D4 dihedral augmentations (or any subset), MC Dropout with `n_mc_samples` stochastic passes, and all four combinations of those modes. Returns a `SlidingWindowOutput` dataclass with `prediction`, optional `tta_uncertainty` (per-pixel std across TTA passes), and optional `mc_uncertainty` (per-pixel entropy or mutual information from MC Dropout).
- Added `FullImageSegmentationDataset` (`dataset_loader/dataset.py`): subclass of `SegmentationDataset` that appends an `"image_path"` key to each sample so `Model.test_step` can georeference prediction output back to the source raster. Designed for use with `batch_size=1` when images have variable spatial dimensions.
- Extended `Model` (`model_loader/model.py`) with sliding-window test mode: set `use_sliding_window_test: true` in the model config to activate full-image inference during `trainer.test()`. New methods `_test_step_sliding_window`, `_build_sw_core`, and `_save_test_prediction` handle per-image inference, lazy `SlidingWindowCore` construction from `cfg.sliding_window_test`, and optional GeoTIFF export via `rasterio`. Metrics now use `torchmetrics.update()` per step and `compute()` in `on_test_epoch_end` so IoU/F1 is computed over complete images rather than averaged over tiles — correct for DDP as well.
- Added `SlidingWindowTestConfig` dataclass (`config_definitions/sliding_window_test_config.py`) with Hydra `ConfigStore` registration under group `sliding_window_test/default`. Covers all `SlidingWindowCore` parameters plus `output_dir` for GeoTIFF export.

## Training Callbacks

- Added `FinalMetricsCallback`: saves all epoch-averaged metrics and losses from the last training epoch to a JSON file via `trainer.callback_metrics`. Relative `output_path` values resolve against `trainer.log_dir` so the file lands alongside TensorBoard/CSV logs. A second hook (`on_test_end`) merges test-set metrics into the same file without overwriting train/val entries. Safe for multi-GPU training via `@rank_zero_only`. Exported from `custom_callbacks` and usable as a Hydra callback with `_target_: pytorch_segmentation_models_trainer.custom_callbacks.FinalMetricsCallback`.

## Image Callbacks

- Added `shuffle_indices_seed` parameter (default `None`) to `ImageSegmentationResultCallback` (and all subclasses via inheritance, including `AutoencoderResultCallback`). When set, `AutoencoderResultCallback` samples a reproducible random subset of validation indices instead of always visualizing the first N rows. The seed is applied once per epoch via `numpy.random.RandomState`, so the shown subset is stable across epochs. When `None`, behaviour is unchanged (first N samples).

## Decoder Upsampling Modes

- Added `upsample_mode` parameter (default `"bilinear"`, fully backward-compatible) to `ProgressiveDecoder`, `GenericDecoder`, `GenericAutoencoder`, and `GenericVariationalAutoencoder`. Three modes available:
  - `"bilinear"`: existing behaviour, `F.interpolate` or `nn.Upsample` + conv refinement.
  - `"transposed_conv"`: learnable `ConvTranspose2d`-based upsampling; supported by both `GenericDecoder` and `ProgressiveDecoder`. Each `ProgressiveDecoder` stage uses a 4×4 / stride-2 transposed conv; `GenericDecoder` uses a single stride-`scale_factor` kernel.
  - `"pixel_shuffle"`: sub-pixel convolution (`Conv2d` → `PixelShuffle(2)`) per stage; supported by `ProgressiveDecoder` only (single-shot channel expansion of `out_channels × scale_factor²` is impractical in `GenericDecoder`, which raises `ValueError` instead).
- Added module-level `_make_upsample_block(mode, ch_in, ch_out)` factory in `generic_autoencoder.py` that constructs a 2× upsampling `nn.Sequential` for any supported mode.
- Updated `GenericVariationalAutoencoderConfig` with `upsample_mode: str = "bilinear"`.
- Added tests for all three modes: shape contracts, gradient flow, dtype preservation, and error guards for invalid/unsupported modes.

## ProgressiveDecoder

- Added `ProgressiveDecoder` to `custom_models/generic_autoencoder.py`: multi-stage convolutional decoder that doubles spatial resolution at each step with two conv+ReLU layers, replacing the single bilinear interpolation of `GenericDecoder`. Supports the same `output_activation` options (`None`, `"sigmoid"`, `"tanh"`) and validates that `scale_factor` is a power of 2.
- Wired `use_progressive_decoder` parameter (default `False`) into `GenericAutoencoder` and `GenericVariationalAutoencoder`. Set to `True` to swap in `ProgressiveDecoder`; also exposed `base_channels` (default 128) and `min_channels` (default 32) for channel schedule control.
- Updated `GenericVariationalAutoencoderConfig` dataclass with `use_progressive_decoder`, `base_channels`, and `min_channels` fields for Hydra/YAML configuration.
- Added 22 tests in `tests/test_generic_autoencoder.py` covering standalone shape contracts (scale factors 2–32), activation bounds, non-power-of-2 and invalid-activation guards, gradient flow, and end-to-end integration with both `GenericAutoencoder` and `GenericVariationalAutoencoder`.

## KL Annealing

- Added `start_after` parameter (default `0`) to `KLAnnealingCallback`. When set to a positive integer, beta is held at `min_beta` for the first `start_after` steps (or epochs when `use_epochs=True`) before the annealing ramp begins. The ramp then spans exactly `annealing_steps` units starting from `start_after`. `KLAnnealingCallbackConfig` exposes the same field. Zero preserves previous behaviour unchanged.

## VAE Loss

- Added `smooth_l1` reconstruction mode to `VariationalAutoencoderLoss` using `F.smooth_l1_loss` (Huber loss). New `smooth_l1_beta` parameter (default `0.1`) controls the L2-to-L1 transition threshold and is independent of the KL `beta` weight. The term is governed by `reconstruction_weight` like all other reconstruction modes.
- Added `ms_ssim` and `smooth_l1_ms_ssim` reconstruction modes to `VariationalAutoencoderLoss` using the existing Kornia `MS_SSIMLoss` configured as pure MS-SSIM by default (`ms_ssim_alpha=1.0`, `ms_ssim_compensation=1.0`). The combined mode exposes `smooth_l1_weight`, `ms_ssim_weight`, `ms_ssim_data_range`, and MS-SSIM kernel parameters, and logs `smooth_l1_loss`, `ms_ssim_loss`, `weighted_smooth_l1_loss`, and `weighted_ms_ssim_loss` alongside the existing VAE loss components.

## Image Callbacks

- Fixed `ImageSegmentationResultCallback.on_validation_epoch_end` ignoring `log_every_k_epochs` — it now skips visualization on non-matching epochs, consistent with `AutoencoderResultCallback` and `EnhancedImageSegmentationResultCallback`.
- Fixed `ImageSegmentationResultCallback.on_validation_epoch_end` mutating `self.n_samples` as side-effect — replaced with local variable.
- Fixed `FrameFieldResultCallback`, `FrameFieldOverlayedResultCallback`, and `PolygonRNNResultCallback` ignoring `log_every_k_epochs` — all now respect the frequency setting.
- Fixed `AutoencoderResultCallback` calling `val_dataloader()` twice — cached in a local variable.
- All callbacks now warn (`logger.warning`) and cap gracefully when `n_samples > len(val_ds)`, instead of silently showing fewer images without explanation.
- Fixed duplicate filenames when multiple crops of the same image are logged: `save_plot_to_disk` now accepts `sample_idx` and embeds it as `_idx{i}` in the filename; TensorBoard tags also include the index.
- Added 5 new tests: `test_save_plot_to_disk_includes_sample_idx`, `test_autoencoder_callback_n_samples_capped_with_warning`, `test_autoencoder_callback_filename_includes_idx`, `test_log_every_k_epochs_skips_non_matching_epochs`, `test_autoencoder_log_every_k_epochs_respected`.

## Reproducibility / Seed

- `set_training_seed` now delegates to `pytorch_lightning.seed_everything` instead of calling `random.seed`/`np.random.seed`/`torch.manual_seed` directly. This ensures `PL_GLOBAL_SEED` is set so DDP-spawned subprocesses inherit the seed automatically.
- `deterministic_cudnn=True` now also calls `torch.use_deterministic_algorithms(True)`, matching the behaviour of `Trainer(deterministic=True)` and covering all ops, not just CuDNN.
- `train()` passes `deterministic=True` to the `Trainer` when `cfg.deterministic_cudnn` is `True`, completing the Lightning integration.
- Added tests: `test_sets_pl_global_seed`, `test_pl_global_seed_uses_seed32`, `test_trainer_gets_deterministic_true_when_deterministic_cudnn`, `test_trainer_no_deterministic_when_cudnn_false`; updated `test_deterministic_cudnn_true` and `test_deterministic_cudnn_false_by_default` to also assert on `torch.are_deterministic_algorithms_enabled()`.

## KL Annealing (VAE)

- Added `KLAnnealingCallback` (`custom_callbacks/kl_annealing_callback.py`): PyTorch Lightning callback that gradually increases the KL weight (`beta`) in `VariationalAutoencoderLoss` during training. Supports three schedules — `linear`, `cosine`, and `cyclical`. Can operate step-based (default) or epoch-based via `use_epochs`. Logs the current beta to TensorBoard as `scheduler/kl_beta` on every update.
- Added `KLAnnealingCallbackConfig` dataclass to `config_definitions/autoencoder_config.py` with Hydra ConfigStore registration under `group="callbacks"`, `name="kl_annealing"`.
- Extended `VariationalAutoencoderLoss.forward()` to return two additional keys — `weighted_reconstruction_loss` and `weighted_kl_loss` — representing the actual contribution of each term to the total ELBO loss. These are automatically logged to TensorBoard alongside the existing `reconstruction_loss` and `kl_loss` keys.
- Added example config `conf/examples/vae_with_kl_annealing.yaml` demonstrating cosine KL annealing over 5000 steps with a free-reconstruction warmup (`min_beta=0`, `max_beta=1`).
- Added 20 unit tests in `tests/test_kl_annealing.py` covering schedule shapes, hook routing, beta clamping, TensorBoard logging, and config validation.
- Added `free_bits: float = 0.0` parameter to `VariationalAutoencoderLoss`. When positive, clamps each latent spatial position's KL to at least `free_bits` nats before averaging — blocking the gradient for collapsed positions so they are not over-regularised while the decoder still gets reconstruction gradients through them. Prevents posterior collapse without requiring careful beta tuning. Recommended: 0.1–0.5 nats for spatial VAEs.
- Added `kl_balance: bool = False` parameter to `VariationalAutoencoderLoss`. When `True`, scales the KL term by `(C × H × W) / (Cz × Hz × Wz)` so reconstruction and KL are proportional to the same total-information budget (matching the theoretical ELBO). Particularly useful when `encoder_depth` is high (e.g. depth=5 yields a ~24× ratio for 224×224 inputs). The raw `kl_loss` logging key is unaffected; only `weighted_kl_loss` and `loss` reflect the scaling.
- Updated `conf/examples/vae_with_kl_annealing.yaml` to demonstrate `free_bits: 0.25` and `kl_balance: true` alongside cosine KL annealing.

## Bug fixes

- Fixed `smooth_l1_ms_ssim` occasionally returning tiny negative losses for near-identical reconstructions. Kornia's pure MS-SSIM branch can produce `1 - MS_SSIM < 0` at floating-point precision when similarity is slightly above `1.0`; the MS-SSIM loss component is now clamped at zero while preserving normal positive values.
- Fixed `VariationalAutoencoderModel` and `AutoencoderModel` not computing or logging YAML-configured `metrics` (e.g. PSNR, SSIM) during training/validation. Both `_shared_step` overrides now extract the reconstruction tensor and call the `MetricCollection` when present.
- Fixed `AutoencoderResultCallback` (and base `ImageSegmentationResultCallback`) producing sepia-tinted images when the dataset uses `albumentations.ToFloat` instead of `albumentations.Normalize`. Root cause: `normalized_input=True` was the default, so ImageNet denormalization (`x * std + mean`) was applied to `[0, 1]` images that were never mean/std-normalized, compressing the range and adding an unequal warm channel shift. Fix: (1) added `normalized_input: false` to the `AutoencoderResultCallback` in `generic_variational_autoencoder_random_crop_folder.yaml`; (2) added `np.clip(0, 1)` after denormalization in `prepare_image_to_plot` to prevent out-of-range values from causing rendering artifacts.

## Autoencoder / VAE stability

- Added `output_activation` parameter to `GenericDecoder`, `GenericAutoencoder`, and `GenericVariationalAutoencoder`. Supported values: `None` (default, unchanged behaviour), `"sigmoid"` (output bounded to `[0, 1]`, correct for uint8/255 targets), `"tanh"` (output bounded to `[-1, 1]`). Without this, the unbounded decoder logits caused PSNR to go negative whenever MSE > 1.
- Fixed KL divergence scaling in `VariationalAutoencoderLoss`: replaced `torch.sum(...) / batch_size` with `torch.mean(...)` so the KL term is a per-element average, matching the scale of `F.mse_loss` and preventing the KL from dominating the total loss with large spatial latents.
- Added `logvar_clamp` parameter to `GenericVariationalAutoencoder`. Clamping log-variance before exponentiation prevents fp16 overflow in `exp(logvar)` and eliminates numerically negative KL values seen with `precision="16"`. Recommended value: `(-4.0, 4.0)` for fp16 training.
- Updated `GenericVariationalAutoencoderConfig` to expose `output_activation` and `logvar_clamp`.

## Tooling CLI

- Added `pytorch-smt-tools` entry point as a generic CLI tooling hub for command-line utilities.
- Added `compute-stats` subcommand (`pytorch-smt-tools compute-stats <yaml>`) that instantiates the training dataset defined in a YAML config, streams all samples through a DataLoader to compute per-channel mean and standard deviation, and writes the results back to the same YAML file.
- The command inserts an `albumentations.Normalize` entry (with the computed mean/std and the correct `max_pixel_value` for the dataset's `image_dtype`) into the `augmentation_list` of every dataset key (`train_dataset`, `val_dataset`, `test_dataset`) found in the YAML.
- If the YAML contains image-visualization callbacks (e.g. `AutoencoderResultCallback`, `ImageSegmentationResultCallback`), the command also updates their `norm_params` and sets `normalized_input: true`, eliminating the need to copy-paste statistics manually.
- Added `--dry-run`, `--skip-callbacks`, `--dataset-key`, `--batch-size`, and `--num-workers` flags.
- Added `click>=8.0.0` and `ruamel.yaml>=0.18.0` as project dependencies (ruamel.yaml preserves YAML comments and formatting on round-trip).
- Added unit tests in `tests/test_compute_dataset_stats.py` with 100% coverage.
- Changed `compute-stats` output format: mean/std values are now written to a top-level `normalization_parameters: {mean: [...], std: [...]}` key, and the `albumentations.Normalize` entry and callback `norm_params` reference them via Hydra interpolation (`${normalization_parameters.mean}`, `${normalization_parameters.std}`) instead of inlining the values directly. This makes it easy to override both at once from the command line or a child config without touching every dataset key.

## Dataset
- Added `WindowedImageDataset` for deterministic sliding-window (grid) patch extraction from rasters without requiring pre-generated masks.
- Added `WindowedImageAutoencoderDataset` specifically for Autoencoder validation/testing, yielding `(image, target)` pairs where `image` can be optionally corrupted while `target` remains clean.
- Added `IterableWindowedImageDataset` and `IterableWindowedImageAutoencoderDataset`, which shard whole source rasters across DataLoader workers to avoid concurrent reads from the same GeoTIFF.
- Both datasets support global indexing across multiple images of varying sizes using efficient binary search (bisect).
- Added `verify_windows` and `window_index_cache` to windowed image datasets so unreadable raster windows can be excluded from indexing during initialisation and the verified window coordinates can be reused on later runs.
- Added `serialize_rasterio_reads`, `rasterio_lock_dir`, and `reopen_rasterio_on_read` to windowed image and random-crop raster datasets so DataLoader workers can serialize reads from the same compressed GeoTIFF on shared storage and optionally avoid persistent GDAL handles.
- Fixed `RasterPatchDataset` linting by defining its module logger before the window-read error path uses it.
- Added example configuration `conf/examples/windowed_image_autoencoder.yaml`.
- Added unit tests in `tests/test_windowed_datasets.py` with 100% coverage.

# Version 1.2.0 - 2026-05-11

## Tests
- Alcançados 100% de test coverage para os módulos `pytorch_segmentation_models_trainer/tools/inference/inference_csv_builder.py` e `pytorch_segmentation_models_trainer/tools/evaluation/csv_builder.py`.
- Adicionados novos arquivos de testes unitários: `tests/test_inference_csv_builder.py`, `tests/test_csv_builder.py` e `tests/test_image_processing_worker.py`.
- Aumentada a cobertura global dos módulos `inference` e `evaluation` através de testes de casos de borda e fluxos de erro.
- Achieved 100% test coverage for all files in the `pytorch_segmentation_models_trainer/config_definitions/` directory.
- Created individual test files for all configuration dataclasses: `test_coco_dataset_config.py`, `test_dataset_config.py`, `test_dataset_distillation_config.py`, `test_edl_config.py`, `test_evaluation_config.py`, `test_experiments_runner_config.py`, `test_fine_tuning_config.py`, `test_inference_config.py`, `test_loss_config_definition.py`, `test_mc_dropout_config.py`, `test_predict_config.py`, `test_tools_config_def.py`, and `test_train_config.py`.

## Bug fixes
- Fixed `TrainConfig` dataclass in `config_definitions/train_config.py` which had an invalid `default_factory` for `callbacks` (was a list instead of a callable) and a problematic `default_factory` for `pl_model` and `model` (was calling `Model()` without required arguments).
- Fixed `LossParamsConfig` in `config_definitions/loss_config_definition.py` where `seg_loss_params` had an incorrect type hint (`SegParamsConfig` instead of `SegLossParamsConfig`).
- Fixed `LossWeightConfig` in `config_definitions/loss_config_definition.py` to use `Any` for the `weight` field, resolving an `OmegaConf` limitation with `Union[float, List[float]]`.

## Dataset
- Added Apache Parquet support for all datasets inheriting from `AbstractDataset`.
- Implemented an automatic caching mechanism that converts `.csv` metadata files to `.cache.parquet` on the first run. Subsequent runs read the Parquet file if the CSV has not been modified, significantly improving metadata loading speed and memory efficiency.
- Metadata files (e.g., `input_csv_path`) can now be provided directly as `.parquet` files.
- Added a CLI tool `csv-to-parquet` for manual conversion of CSV datasets to Parquet (supports single files and recursive directory conversion).
- Integrated `pyarrow` as a new dependency.
- Added unit tests for Parquet reading, caching logic, and CLI tool in `tests/test_dataframe_utils.py`.

## Experiments Runner

- Added `ExperimentsRunner` class (`tools/experiments_runner/experiments_runner.py`) that runs successive training experiments in series, each with an isolated seed and output directory.
- Seeds can be specified explicitly (`seeds: [42, 101, 28]`) or generated automatically at runtime by supplying only `n_runs: 5`. Providing both values is accepted when they are consistent; a conflict raises a `ValueError` with a clear message.
- Each run receives its seed via the existing `set_training_seed()` mechanism (Python `random`, NumPy, PyTorch CPU/CUDA, DataLoader workers), and writes checkpoints and logs to `<output_base_dir>/run_<idx:02d>_seed<seed>/` — the seed is visible directly in the filesystem path.
- Wall-clock training time and all Lightning `callback_metrics` (`train/*`, `val/*`, `test/*`) are captured per run, including test metrics when a `test_dataset` block is present.
- When `save_summary: true` (default), a `summary.csv` is updated incrementally after each run with per-run rows plus aggregated `mean` and `std` rows for all metrics and the training duration.
- After every completed run a `runner_state.json` is written to `output_base_dir`. Set `resume: true` in the config to skip already-completed runs on restart; auto-generated seeds are loaded from the state file so they remain stable across restarts.
- If a `logger:` block is present in the training config, the runner stamps the run identity into it: `version` is set to `"run_<idx:02d>_seed<seed>"` for TensorBoard/CSV loggers; `name` is appended with the same tag for WandB-style loggers.
- Added `ExperimentsRunnerConfig` dataclass in `config_definitions/experiments_runner_config.py` with new `resume` field, registered in Hydra's ConfigStore.
- Added new dispatch mode `run-experiments` in `main.py`.
- Added example configuration `conf/examples/experiments_runner.yaml` (UNet / ResNet-34, 3 fixed seeds).
- Added user documentation `website/docs/user-guide/experiments_runner.md`.
- Added 51 unit tests in `tests/test_experiments_runner.py` covering validation, seed resolution, config mutation, logger injection, metric collection, state file persistence, resume logic, and the full `run()` integration with a mocked trainer.

## Dataset Distillation
- Added `dataset_distillation.py` utilities for dataset distillation using Coreset of Medoids (Optimal Quantization).
- Implemented `extract_all_latents` for high-throughput embedding extraction from trained Autoencoders.
- Implemented `find_coreset_medoids` using K-Means and L2 distance (`torch.cdist`) to find representative real samples closest to cluster centroids.
- Added `KMeansClusteringTool` for orchestrating DDOQ pipelines, including OOM-safe Medoid search and Voronoi weight calculation.
- Implemented **DDOQ (Dataset Distillation by Optimal Quantization)** with variance reduction heuristics (Square Root) and a toggle for Vanilla density weights.
- Added `DDOQDistilledDataset` which returns the triplet `(image, mask, weight)`, supporting both hard-labels and teacher-generated soft-labels.
- Added `StudentSegmentationModel` (`pl.LightningModule`) implementing the DDOQ weighted loss: `min_theta sum(w * Loss(x, y, theta))`.
- Added support for **Adaptive K search** via the Elbow Method (Perpendicular Distance) in `kmeans_calculator.py`.
- Added utilities to save and load DDOQ results (indices and weights).
- Added `DatasetDistillationConfig` Hydra dataclass and registered it in the ConfigStore.
- Added example configuration `conf/examples/dataset_distillation.yaml`.
- Added user documentation in `website/docs/user-guide/dataset_distillation.md`.

## GPU K-Means
- Added `MiniBatchKMeans` PyTorch implementation for high-performance clustering on GPU.
- Added `KMeansClusteringTool` for orchestrating clustering pipelines with GeoPandas and PostGIS support.
- Supports K-Means++ initialization and efficient mini-batch updates for large datasets.
- Added GeoParquet and PostGIS export capabilities for clustered spatial data.

## Autoencoder
- Added `GenericVariationalAutoencoder` with SMP/HuggingFace encoder support, posterior `mu`/`logvar` projections, and the reparameterization trick for differentiable latent sampling.
- Added `VariationalAutoencoderLoss`, a composite reconstruction-plus-analytic-KL objective supporting MSE, L1, and BCE-with-logits reconstruction terms.
- Added `VariationalAutoencoderModel` to log total, reconstruction, and KL losses across train, validation, and test steps.
- Added Hydra dataclasses, API/user documentation, and a complete `AutoencoderRandomCropDataset` VAE example config with random horizontal, vertical, and transpose mirror flips.
- Moved image-only datasets to `dataset_loader/image_dataset.py` (`ImageDataset`, `CSVWindowedImageDataset`, `TiledInferenceImageDataset`, `AutoencoderDataset`, and `AutoencoderRandomCropDataset`), while keeping lazy compatibility exports from `dataset_loader.dataset` for existing configs.
- Added `AutoencoderRandomCropDataset` for self-supervised reconstruction from unlabeled image folders or CSV-backed full-size rasters. It discovers images recursively, supports deterministic train/validation splits, rasterio windowed random crops, selected bands, dtype handling, and input-only corruption augmentations.
- Added Hydra dataclasses and a folder-based example config for random-crop autoencoder training.
- Added `GenericAutoencoder` model supporting SMP and Transformers encoders.
- Added `AutoencoderModel` LightningModule for image reconstruction tasks.
- Added `AutoencoderDataset` for self-supervised learning and reconstruction.
- Added `AutoencoderResultCallback` for side-by-side visualization of input and reconstructed images during validation.
- Added example configuration `conf/examples/generic_autoencoder.yaml`.
- Updated documentation in `website/docs/user-guide/generic_autoencoder.md`.

# Version 1.1.0 - 2026-04-28

## Bug fixes

- Fixed `tests/test_build_mask.py::Test_BuildMask::test_build_output_dirs_raises_exception`: changed the output path to be a sub-directory of the input path in the test, ensuring the path validation logic in `build_destination_dirs` is correctly triggered and the expected exception is raised.
- Fixed `tests/test_configs/predict.yaml` Hydra composition: added the `@_global_` package override to the `train_config_used_in_predict_test` default inclusion. This ensures the configuration fields are merged into the root scope, allowing `train_dataset.input_csv_path` to be successfully overridden during prediction tests.
- Fixed `NameError: name 'DictConfig' is not defined` in `dataset_loader/dataset.py` (`load_augmentation_object`): `DictConfig` was used but not imported from `omegaconf`, causing all augmentation loading to silently fall back to raw OmegaConf objects and crash with `albumentations >= 2.x` when `A.Compose` tried to access `.available_keys` on them.
- Fixed `Model._unpack_batch` (`model_loader/model.py`) to respect the `image_key` and `mask_key` config fields (was hardcoded to `"image"` / `"mask"`). Also propagated the fix to `_shared_step` so training/validation steps honour custom keys end-to-end.
- Fixed `ValueError: prefetch_factor option could only be specified in multiprocessing` in `Model.train_dataloader`, `val_dataloader`, and `test_dataloader`: when `num_workers=0`, `prefetch_factor` is now set to `None` as required by PyTorch's DataLoader API.
- Fixed `MCDropoutInferenceProcessor` (`tools/inference/mc_dropout_inference_processor.py`) to save uncertainty rasters with suffix `_mc_uncertainty` instead of the generic `_uncertainty` from the parent class, matching the test expectation and making it distinguishable from TTA uncertainty maps.
- Fixed `merge_lora_weights` (`fine_tuning/lora_utils.py`) to use `is_peft_model()` for the PEFT check rather than a local `isinstance` guard; this makes the function testable without a real PEFT installation and consistent with `is_peft_model`.
- Fixed `TimmEncoderWithSMPDecoder` (`custom_models/timm_models.py`) for SMP 0.5.0 compatibility: replaced removed `use_batchnorm` kwarg with `use_norm` in `UnetDecoder.__init__`, and changed the decoder `forward` call to pass features as a single list instead of splatted positional arguments (both `UnetDecoder` and `FPNDecoder` now use `forward(features: list)` in SMP 0.5.x).
- Updated `test_caches.py::TestClassPresenceCacheAutoSave::test_auto_save_json_structure` to account for the `_config` metadata key now present in the class-presence cache JSON, filtering it out before counting data entries.
- Fixed `Model._shared_step` (`model_loader/model.py`) to apply `_prepare_preds_for_metrics` before computing train/val metrics: binary models output `[B, 1, H, W]` but torchmetrics expects `[B, H, W]`, causing a shape mismatch `RuntimeError` during training. The same fix was applied to the per-class IoU path.
- Fixed `test_frame_field_model.py::_make_ff_batch`: `class_freq` was built as `torch.ones(B)` (1-D) but `compute_seg_loss_weights` in `base_loss.py` sums over `dim=1`, requiring `[B, C]`. Also added the missing `gt_crossfield_angle: torch.zeros(B, 1, H, W)` key, required by `compute_gt_field` when `compute_crossfield: true`.
- Fixed `mod_polymapper.py` validation metric logging: added `numel() > 0` guard to skip empty tensors (produced when no polygons are detected in `fast_dev_run`), and added `.float()` before `.mean()` to handle Long-dtype metric values, preventing `ValueError: tensor must have a single element` and `RuntimeError: mean() dtype`.
- Fixed `test_polygonizer.py::test_polygonizer_acm_processor`: replaced `geopandas.testing.geom_almost_equals` (fixed 5×10⁻⁷ m tolerance, too strict for GeoJSON coordinate rounding) with a 1 cm tolerance wrapper; regenerated the `acm_polygonizer.geojson` baseline because the ACM algorithm produces different vertex coordinates with newer shapely/geopandas.
- Fixed `custom_callbacks/image_callbacks.py`: `CombinedLoader.loaders` was renamed to `CombinedLoader.iterables` in PyTorch Lightning ≥ 2.x; added a `getattr` fallback so the callback works on both old and new PL versions. Also fixed the follow-up `DataLoader.loader.dataset` chain: PL ≥ 2.x exposes plain `DataLoader` objects in `iterables`, so `.dataset` is now accessed directly with a fallback to the old `.loader.dataset` path.

## Installation & Environment

- Migrated to `uv` as the primary project and dependency manager.
- Added `uv sync` as the recommended installation method in `README.md` and documentation.
- Updated project requirements to Python 3.12+ and PyTorch 2.0+ (Lightning 2.4+).
- Updated website documentation (`website/docs/getting-started/installation.md`) with comprehensive `uv` installation guide and updated troubleshooting for CUDA 11.8.

## Reproducibility (Training Seed)

- Added `seed: Optional[int]` and `deterministic_cudnn: bool` fields to the `TrainConfig` dataclass (`config_definitions/train_config.py`). Both default to `None` / `False` so all existing configs are fully backward-compatible.
- Added `set_training_seed(seed, deterministic_cudnn=False)` utility function (`utils/seed_utils.py`). A single call seeds all randomness sources before model or dataset creation: Python `random`, NumPy `np.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, and `PYTHONHASHSEED`. Optionally sets `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`. Returns a `torch.Generator` seeded with the same value for use in DataLoaders.
- Modified `train()` (`train.py`) to call `set_training_seed` as the very first operation when `cfg.seed` is present, ensuring model weight initialisation (SMP, timm, HuggingFace, custom architectures) is also reproducible.
- Modified `_worker_init_fn` (`dataset_loader/dataset.py`) to additionally seed Python's `random` module alongside NumPy. Since PyTorch sets `torch.initial_seed() = global_seed + worker_id` per worker automatically, both seeds are deterministic and unique per worker once a global seed is set.
- Modified `Model.train_dataloader`, `Model.val_dataloader`, and `Model.test_dataloader` (`model_loader/model.py`) to pass a `torch.Generator().manual_seed(cfg.seed)` to each `DataLoader` when `cfg.seed` is set, making the shuffle sampler sequence reproducible. Added `Model._make_dataloader_generator()` helper method.
- Added reference YAML config `conf/examples/reproducible_training.yaml` with inline comments explaining every field and listing all controlled randomness sources.
- Added reproducibility block (commented) to `conf/examples/smp_mit_b2.yaml` so users can enable it in one line.
- Added user documentation `website/docs/user-guide/reproducibility.md` covering the `seed` field, `deterministic_cudnn` trade-offs, Python API usage, and known limitations.

## MC Dropout (test-time uncertainty)

- Added `mc_dropout_utils.py` (`utils/mc_dropout_utils.py`): three pure utility functions with no inference-framework dependency. `enable_mc_dropout(model)` sets all `Dropout` / `Dropout2d` / `Dropout3d` layers to train mode while leaving the rest of the model in eval mode (BatchNorm keeps running statistics, only dropout randomness is re-enabled). `warn_if_no_dropout(model)` emits a `UserWarning` if the model has no dropout layers — in that case all T samples are identical and uncertainty is zero. `compute_uncertainty(samples, mode)` accepts a `[T, B, C, H, W]` tensor of softmax probabilities and returns `[B, 1, H, W]` uncertainty: `"entropy"` computes predictive entropy of the mean distribution (total uncertainty); `"mutual_information"` computes BALD — the difference between the entropy of the mean and the mean of the individual entropies (epistemic uncertainty only).
- Added `MCDropoutInferenceProcessor` (`tools/inference/mc_dropout_inference_processor.py`): extends `MultiClassInferenceProcessor` with MC Dropout inference. Overrides `predict_and_merge` to run `n_samples` stochastic forward passes per tile (after calling `enable_mc_dropout`), average the softmax probabilities for the class prediction, and — only when `export_uncertainty_map=True` — compute and merge the per-pixel uncertainty map. Uncertainty tensors are only allocated when requested, keeping the no-uncertainty path free of extra memory cost. Overrides `process` to skip the striped inference path (which uses a single TileMerger and cannot merge uncertainty); a warning is logged for large images. Exports `{stem}_mc_uncertainty.tif` (float32 single-band GeoTIFF, range `[0, log C]`) alongside the segmentation output when `export_uncertainty_map=True`.
- Modified `MultiClassInferenceProcessor` (`tools/inference/inference_processors.py`): added three new parameters `export_uncertainty_map` (default `False`), `uncertainty_mode` (default `"entropy"`), and `output_uncertainty_dir` (default `None`). When `tta_mode` is set and `export_uncertainty_map=True`, per-sample softmax probabilities are kept during the TTA loop and used to compute uncertainty via `compute_uncertainty()`; the result is merged via a separate `TileMerger` and exported as `{stem}_uncertainty.tif`. The no-uncertainty path (default) is fully unchanged. Added `_save_uncertainty_raster` helper for writing the float32 GeoTIFF with source CRS and transform preserved.
- Added `MCDropoutInferenceProcessorConfig` (`config_definitions/mc_dropout_config.py`): Hydra dataclass registered in the ConfigStore under `group="inference_processor"`, `name="mc_dropout"`. Fields: `n_samples`, `uncertainty_mode`, `export_uncertainty_map`, `num_classes`, `model_input_shape`, `step_shape`, `output_uncertainty_dir`.
- Added reference YAML config `mc_dropout_inference.yaml` under `conf/examples/` with inline comments explaining the `decoder_dropout` requirement and the `export_uncertainty_map` flag.

## Evidential Deep Learning (EDL)

- Added `EvidentialWrapper` (`custom_models/edl_wrapper.py`): architecture-agnostic wrapper that replaces Softmax with a Dirichlet parameterisation (`evidence = Softplus(logits)`, `alpha = evidence + 1`). Works with any model that returns `[B, K, H, W]` tensors including SMP, HuggingFace, timm, and custom models. Forward pass returns a dict with `logits`, `evidence`, `alpha`, `probs`, and `uncertainty` keys. Handles tuple, dict, and plain-tensor model outputs automatically.
- Added `EvidentialMSELoss` and `EvidentialKLLoss` (`custom_losses/edl_loss.py`): two-component EDL loss designed for use with the existing `CompoundLoss` / `MultiLoss` epoch-weight scheduling mechanism. `EvidentialMSELoss` computes the MSE integrated analytically over the Dirichlet distribution (bias² + variance terms). `EvidentialKLLoss` computes `KL[Dir(α̃) || Dir(1,...,1)]` after removing evidence for the correct class, penalising residual wrong-class evidence. KL annealing is expressed as a dynamic weight list in the YAML — no custom scheduler needed.
- Added `edl_utils.py` (`custom_losses/edl_utils.py`): analytic helpers for Dirichlet statistics: `one_hot_encode` (hard + soft label support, ignore_index handling), `dirichlet_strength`, `epistemic_uncertainty` (u = K/S), `dirichlet_kl_divergence`, `kl_divergence_to_uniform`, `edl_kl_regulariser`.
- Modified `Model._shared_step` to detect `EvidentialWrapper` output (dict with `"alpha"` key): `probs` is extracted for metrics and logging; mean uncertainty `edl/{prefix}_uncertainty` is logged automatically at each step. The change is backward-compatible — non-EDL models are unaffected.
- Added `EvidentialWarmupCallback` (`custom_callbacks/edl_callbacks.py`): three-phase encoder freeze schedule for fine-tuning. Phase 1 (`epoch < warmup_epochs`): encoder frozen. Phase 2 (`warmup_epochs ≤ epoch < partial_unfreeze_epoch`): last two encoder stages unfrozen. Phase 3 (`epoch ≥ partial_unfreeze_epoch`): full encoder unfrozen. Setting `freeze_encoder=False` (training from scratch) disables all freezing while preserving the logging hooks.
- Added `EvidentialUncertaintyVisualizationCallback` (`custom_callbacks/edl_callbacks.py`): logs a 4-column diagnostic grid `[input | predicted class | uncertainty map | ground truth]` every N validation epochs. Compatible with TensorBoard, WandB, and plain file-system fallback.
- Added `EvidentialInferenceProcessor` (`tools/inference/edl_inference_processor.py`): extends `SingleImageInfereceProcessor` with separate `TileMerger` instances for probabilities and uncertainty. Exports a single-band float32 GeoTIFF of the uncertainty map (u = K/S) via `save_uncertainty_raster`, preserving source CRS and transform exactly. Optional alpha band export via `export_alpha=True`.
- Added `edl_config.py` (`config_definitions/edl_config.py`): Hydra dataclass configs for `EvidentialWrapper`, `EvidentialMSELoss`, `EvidentialKLLoss`, `EvidentialWarmupCallback`, `EvidentialUncertaintyVisualizationCallback`, and `EvidentialInferenceProcessor`, all registered in the ConfigStore.
- Added reference YAML configs `edl_from_scratch.yaml` and `edl_finetune.yaml` under `conf/examples/` with inline comments explaining every field.

## RandomCropSegmentationDataset

- Added `RandomCropSegmentationDataset`: reads large GeoTIFF images on-the-fly using rasterio windowed reads instead of pre-generating tiles on disk. Eliminates the disk-space overhead of a tile library and allows crop size, augmentation, and sampling strategy to be changed without reprocessing data.
- Per-worker LRU cache (`_RasterioLRUCache`) keeps a configurable number of open `DatasetReader` handles (`lru_cache_size`, default `64`) to avoid repeated rasterio open/close overhead.
- `class_balanced_sampling`: weights image selection by inverse class frequency so images containing rare classes are sampled more often. Computed once at dataset initialisation from mask histograms in the CSV.
- Class-aware `CutMix` (`cutmix_prob`, `cutmix_alpha`): pastes a rectangular region from a second crop chosen to maximise class diversity.
- `ClassMix` (`classmix_prob`): copies a randomly selected class region from a second image and pastes it onto the primary crop; particularly effective for rare classes.
- `soft_labels` mode: returns float masks in `[0, 1]` for label-noise and probabilistic annotation workflows. The `_shared_step` training loop detects soft labels automatically and uses the appropriate loss path.
- `grid_mode` / `grid_step`: switches from random crop positions to a deterministic sliding-window grid for reproducible validation coverage and pseudo-labelling. `configure_optimizers` accounts for grid mode when computing `steps_per_epoch` for `OneCycleLR`.
- Added `RandomCropSegmentationDatasetConfig` dataclass.

## Mixture of Experts Models

- Added `UPerNetMoE` (`custom_models/upernet_moe.py`): UPerNet variant that replaces fusion and/or FPN convolutions with `MoEConv2dReLU` blocks. Supports `token_choice` (each token picks top-k experts) and `expert_choice` (each expert picks top-k tokens) routing, configurable noise injection, capacity factor, and an optional shared dense expert. Load-balancing auxiliary loss is automatically detected and added to the training loss in `_shared_step`.
- Added `UPerNetMEDoE` (`custom_models/upernet_medoe.py`): extends `UPerNetMoE` with structured expert dropout during training (randomly drops a fraction of experts per forward pass) to improve regularisation and reduce reliance on any single expert. `_shared_step` automatically logs `extra/train_medoe_expert_utilization` and `extra/train_medoe_expert_entropy` when a MEDoE model is detected.

## Dual-Head Training

- Added `UPerNetDualHead` (`custom_models/upernet_dual_head.py`): UPerNet with two independent decoders sharing a single encoder. Head A is supervised with hard labels (integer class indices); Head B is supervised with soft labels (float probabilities). A consistency loss couples the two heads during training. `inference_head` controls which head is active at inference time: `"A"`, `"B"`, or `"average"` (default).

## TTA improvements

- Added `tta_mode` compact interface: passing `tta_mode: "d4"` or `tta_mode: "flip"` to any inference processor or to `test_step` automatically selects the corresponding augmentation preset (`d4` = all 8 D4 symmetries; `flip` = 4 flip/rotation combinations), without listing augmentations explicitly.
- `SingleImageInfereceProcessor` now accepts `tta_mode` as an alias for `use_tta=True` + the corresponding augmentations list. Backward-compatible with the existing `use_tta` + `tta_augmentations` interface.
- `MultiClassInferenceProcessor` now accepts `tta_mode` (replaces the previous `use_tta` parameter on that class).
- `_get_tta_augmentations()` in `Model` checks `cfg.tta_mode` first; falls back to `cfg.use_tta` + `cfg.tta_augmentations` for backward compatibility.

## MultiClassInferenceProcessor improvements

- Added striped inference (`make_inference_striped`): very large images are automatically split into horizontal stripes when pixel count exceeds `striped_threshold_pixels` (default 50 MP), processed in parallel via `ThreadPoolExecutor`, and reassembled in-memory. Stripe height is configurable via `stripe_height` (default 4096 px).
- Added confidence map output: `confidence_mode` (`"max_prob"` or `"entropy"`) computes per-pixel confidence scores alongside the class prediction. Saved to `output_probs_dir` when provided.
- Added `tile_weight` parameter (passed through to `AbstractInferenceProcessor`) to control how overlapping tile predictions are merged.
- `process()` override: automatically routes each image to the striped or standard inference path based on image size.

## Callbacks

- Added `EMACallback`: maintains an exponential moving average of model weights (configurable `decay`). During validation the shadow EMA weights are swapped in so validation metrics reflect the averaged model; the original weights are restored immediately after. Checkpoints saved during a validation epoch contain the EMA weights.
- Added `MixStyleCallback`: applies MixStyle feature-level domain augmentation via forward hooks on selected encoder stages. `stages` controls which encoder stage indices receive the hook; `p` and `alpha` control application probability and Beta distribution parameter respectively.

## LR Warmup

- Added `warmup_epochs` support in `hyperparameters`: a linear LR warmup is prepended to any scheduler (except `OneCycleLR`, which has its own warmup via `pct_start`). The framework automatically subtracts `warmup_epochs` from `T_max` (or equivalent period parameters) so the total scheduled duration remains correct.

## Inference pipeline

- `predict_from_batch.py` updated: when `inference_processor` is present in the config, batch prediction is routed through `instantiate_inference_processor`, enabling sliding-window, striped, and TTA inference modes. The legacy `trainer.predict()` path is preserved for backward compatibility.
- `InferenceProcessorConfig` and `PredictSingleImageConfig` updated with new fields: `tta_mode`, `tile_weight`, `confidence_mode`, `striped_threshold_pixels`, `stripe_height`, `output_probs_dir`.

## Domain Adaptation — DANN with Gradient Reversal

- Added `GradientReversalFunction` and `GradientReversalLayer` (`domain_adaptation/methods/gradient_reversal.py`): a `torch.autograd.Function` implementing the identity forward pass with gradient negation in backward, wrapped in a parameter-free `nn.Module` with a `set_lambda()` method.
- Added `DomainClassifier` (`domain_adaptation/methods/dann.py`): resolution-agnostic MLP domain classifier using `AdaptiveAvgPool2d(1)` so it works with any encoder spatial size.
- Added `DANNMethod` (`domain_adaptation/methods/dann.py`): full DANN implementation via `BaseDomainAdaptationMethod`. Features: `requires_features=True`, configurable `feature_layer`, dedicated `discriminator_lr` parameter group, and GRL lambda initialized to 0 to avoid adversarial pressure at epoch 0.
- Added `step_mode` parameter to `DANNMethod` (`"epoch"` or `"batch"`): controls the granularity at which the lambda schedule is applied. `"batch"` mode updates λ every training step via the new `on_train_batch_start` hook, producing smoother growth closer to the original Ganin et al. implementation; `"epoch"` (default) updates once per epoch.
- Added `_current_lambda` attribute to `DANNMethod`: caches the most recently computed lambda so `DomainAdaptationModel._get_lambda_da()` always returns the correct value regardless of update granularity.
- Added `on_train_batch_start` lifecycle hook to `BaseDomainAdaptationMethod` (no-op default) and forwarded it in `DomainAdaptationModel.on_train_batch_start`.
- Updated `DomainAdaptationModel._get_lambda_da()` to prefer `method._current_lambda` when present, falling back to the epoch-level schedule query.
- Refactored `BaseLambdaScheduler.get_lambda` signature from `(epoch, total_epochs)` to `(step, total_steps)` — the same formula, now granularity-agnostic. All scheduler subclasses (`ConstantScheduler`, `LinearScheduler`, `DANNScheduler`) updated accordingly.
- Added full working example config (`conf/examples/dann_domain_adaptation.yaml`) for U-Net ResNet-34 with DANN.
- Added test suite for GRL (`tests/test_gradient_reversal.py`, 17 tests) and DANN (`tests/test_dann_method.py`, 49 tests including 12 new `TestDANNMethodStepMode` tests).
- Added dedicated DANN user guide (`website/docs/advanced/dann-method.md`) covering mechanism, `in_channels` lookup table, full config reference, `step_mode` guidance, monitoring, and limitations.
- Updated `website/docs/advanced/domain-adaptation.md` with a "Built-in Methods" section linking to the DANN guide.
- Updated `website/docs/advanced/domain-adaptation-implementing-methods.md` Example 2 to use the built-in `GradientReversalLayer` and add a callout pointing to the dedicated DANN guide.

## Domain Adaptation — Initial structure

- Added initial domain adaptation module (`domain_adaptation/`) with an extensible base class (`BaseDomainAdaptationMethod`), feature hook extraction (`feature_hooks.py`), adaptation schedulers (`schedulers.py`), and a monitoring callback (`callbacks/monitor_callback.py`).
- Added `DomainAdaptationModel` (inherits `Model`) that orchestrates source/target dataloaders, adaptation loss weighting, and per-epoch scheduler stepping.
- Added `DomainAdaptationConfig` dataclass in `config_definitions/domain_adaptation_config.py`.
- Added comprehensive test suite for domain adaptation (`test_base_method.py`, `test_domain_adaptation_config.py`, `test_domain_adaptation_model.py`, `test_feature_hooks.py`, `test_schedulers.py`).
- Added documentation: user guide (`advanced/domain-adaptation.md`), config reference (`advanced/domain-adaptation-config-reference.md`), and implementing custom methods guide (`advanced/domain-adaptation-implementing-methods.md`).

## Test Time Augmentation (TTA)

- Added `tools/tta/tta.py` implementing TTA with all 8 symmetries of the D4 dihedral group (4 rotations × 2 flips). Each augmentation has an exact inverse so predictions are de-augmented and averaged with no spatial artifacts.
- Added `apply_tta()` helper for applying TTA to any segmentation model callable.
- Exposed `use_tta` and `tta_augmentations` fields on all inference processor classes and `InferenceProcessorConfig`/`PredictSingleImageConfig`. `SingleImageFromFrameFieldProcessor` automatically skips the `crossfield` output during TTA de-augmentation.
- `test_step()` in `Model` now applies TTA when `cfg.use_tta=True`.
- Added TTA user guide (`website/docs/advanced/tta.md`) and inference documentation section.

## Transformer & Foundation Model Support

- Added `HuggingFaceSegmentationWrapper` (`custom_models/huggingface_models.py`): loads any `AutoModelForSemanticSegmentation` from the Hub or local path, bypasses the HF processor, and upsamples logits back to input resolution.
- Added `TimmEncoderWithSMPDecoder` (`custom_models/timm_models.py`): combines a `timm` `features_only` backbone with SMP UNet/FPN/PAN decoders.
- Added `TerraTorchSegmentationWrapper` (`custom_models/terratorch_models.py`): bridges TerraTorch foundation model encoders (Prithvi, Clay, SatMAE) with a linear or FPN segmentation head; supports single- and multi-temporal inputs.
- Added `ModelOutputAdapter` (`custom_models/transformer_adapters.py`): normalises any model output (HF dataclass, dict, tuple, or plain tensor) to a `(B, C, H, W)` tensor with optional bilinear upsampling.
- Added LoRA / PEFT fine-tuning support (`fine_tuning/lora_utils.py`): `apply_fine_tuning_strategy()` supports `full`, `freeze_backbone`, `linear_probe`, and `lora` strategies; `LoraAdapterConfig` and `FineTuningConfig` dataclasses added; `merge_lora_weights()` for deployment.
- `predict.py` now auto-merges LoRA adapter weights before inference; a `keep_lora_adapters` flag skips the merge for fine-tuning resumption.
- Hardened training loop in `Model`: `_unpack_batch()` replaces fragile `batch.values()` unpacking with configurable `image_key`/`mask_key`; `set_encoder_trainable()` no longer assumes a `.encoder` attribute; `_prepare_preds_for_metrics()` guards metric calls against malformed outputs.
- Added 6 example YAML configs: `smp_mit_b2.yaml`, `smp_tu_convnext.yaml`, `segformer_hf.yaml`, `segformer_lora.yaml`, `vit_linear_probe.yaml`, `prithvi_terratorch.yaml`.
- Added `[transformers]` pip extras group and a dedicated CI job for the transformer test suite.

## RasterPatchDataset

- Added `RasterPatchDataset` (`dataset_loader/raster_patch_dataset.py`): scans image/mask directory pairs recursively and exposes every `patch_size × patch_size` window (with configurable stride) as an independent dataset item. Global index to `(image, row, col)` mapping runs in O(log N) via `bisect` over cumulative patch counts; rasterio windowed reads ensure full images never enter RAM.
- Supports augmentations, `selected_bands`, `image_dtype`, `mask_extension`, `n_classes` (binary binarisation when `n_classes=2`), and `reset_augmentation_function`.
- Emits `UserWarning` for orphaned mask files (mask without a corresponding image) to surface dataset misconfiguration.
- Added `RasterPatchDatasetConfig` dataclass and example YAML (`conf/examples/raster_patch_segmentation.yaml`).

## Dataset improvements

- Added `test_dataset` support with `test_step()`, `test_dataloader()`, and `test_metrics` (prefixed `test/`) in `Model` and `FrameFieldSegmentationPLModel`. `trainer.test()` is now called automatically after `trainer.fit()` when `test_dataset` is present in the config. This completes the three-way dataset split: `train_dataset` → training loop; `val_dataset` → per-epoch monitoring during fit; `test_dataset` → final held-out evaluation after fit.
- Added `test_dataset` field to `TrainConfig` dataclass and `test_dataset` block to all example YAML configs.
- Added `SegmentationDatasetFromFolder`: a new dataset class that discovers image/mask pairs recursively from two root folders, without requiring a CSV file. Matching is done by relative subfolder path and file stem. Supports all parameters of `SegmentationDataset`. Raises `ValueError` when no valid pairs are found.
- `SegmentationDataset.__init__` now accepts an optional `df` parameter (pre-built `pd.DataFrame`) in addition to `input_csv_path`, enabling programmatic dataset creation without a CSV file on disk. Fully backwards-compatible.
- Added configurable `image_dtype` field to `SegmentationDataset`, `RandomCropSegmentationDataset`, and their configs, accepting `uint8` (default), `uint16`, `float32`, or `native`. Auto-normalization scales correctly per dtype (`/255`, `/65535`, or no division). Fully backwards-compatible.

## Inference improvements

- Added `normalize_max_value` parameter to all inference processor classes (`AbstractInferenceProcessor` and all subclasses), exposing Albumentations' `max_pixel_value` for the normalization step. Default `None` preserves the previous behaviour (`255.0`). Use `normalize_max_value: 65535.0` for uint16 imagery or `1.0` for pre-normalized float32.

## Bug fixes

- Fixed bug in `Model.__init__`: `gpu_val_transform` and `gpu_train_transform` were accessed via `cfg.val_dataset`/`cfg.train_dataset` without checking if those keys exist, causing `AttributeError` when the corresponding dataset config was omitted.
- Fixed `val_dataloader()` to return `None` gracefully when `val_ds` is `None` (i.e. `val_dataset` absent from config), allowing training-only runs without a validation loop.
- Removed the orphan `set_test_dataset()` method from `FrameFieldSegmentationPLModel` (superseded by the new `test_ds` attribute set in `Model.__init__`).

# Version 1.0.1

- Bug fix on prediction in a multi gpu environment;

# Version 1.0.0

- Updated to newest pytorch lightning;
- Semantic Segmentation model updated for multi class;
- New image callback for multi class semantic segmentation;
- Added improvements for OneCycleLR scheduler (automatic calculation of steps_per_epoch);
- Added band selection on SemanticSegmentation dataset;
- Added compound_loss for Semantic Segmentation models;
- Added experiment evaluation pipeline;
- New multi class semantic segmentation inference pipeline (the old one worked only on binary semantic segmentation);
- Bug fixes on inferences;

# Version 0.17.0

- New evaluation metrics;
- New evaluation on test set;
- New inference service with image upload;
- Bug fixes;

# Version 0.16.4


- sahi version bump;
- Bug fix with parameter grid on image callbacks and mod polymapper.

# Version 0.16.3

- Bug fixes on ModPolymapper training when some parts are frozen.

# Version 0.16.2

- Bug fix on ModPolyMapper when choosing not to evaluate while training.
- Added the option of freezing some parts of ModPolyMapper.

# Version 0.16.1

- Dependencies fix.

# Version 0.16.0

- New Mod PolyMapper model;
- Matching methods added;
- Evaluation methods added;

# Veresion 0.15.0

- New Naive Mod PolyMapper model (Object Detection + PolygonRNN);
- New Naive Mod Polymapper dataset;
- New callback: Frame Field Only Crossfield Warmup Callback;
- New inference processors for Object Detection and PolygonRNN;
- Bug fix on object detection model;
- Bug fix on bounding box mask building;
- Bug fix on polygon iou with invalid geometries;
- Minor code refactor;

# Veresion 0.14.2

- Bug fix on PolygonRNN polygon tokenizer.

# Veresion 0.14.1

- Bug fix on convert dataset;
- Bug fix on PolygonRNNDataset;
- Bug fix on PolygonRNNResultCallback when using gpu;
- Bug fix on PolygonRNNPLModel;

# Version 0.14.0

- Vector IOU;
- Polis metric added;
- IoU added to PolygonRNN training loop;
- Object detection visualization callback added;
- PolygonRNN visualization callback added;
- Bug fix on polygon building on build mask geometry handling;

# Version 0.13.1

- Bug fixes on SegLoss parameters;

# Version 0.13.0

- Dataset conversion added. It is possible to convert between some formats of dataset;
- Tversky Loss and Focal Tversky Loss added;
- LabelSmoothingLoss added;
- MixUpAugmentationLoss added;
- KnowledgeDistillationLoss added;
- Mixup augmentation added to Frame Field Model;

# Version 0.12.1

- Bug fixes on mask building;
- Bug fixes on detection model training.
- New mode on build masks;

# Version 0.12.0

- Minor improvements on polygonization methods;
- Inference server added;


# Version 0.11.0

- Gradient Centralization added;


# Version 0.10.0

- Object Detection added;
- Instance Segmentation added;

# Version 0.9.0

- PolygonRNN model added;
- Added the option of choosing the number of images on ImageCallback;
- Added the option of adding created masks to existing csv;
- Added the option of generating bounding boxes in create masks;
- Added the option of converting csv dataset to coco dataset;

# Version 0.8.2

- Fixes on requirements;


# Version 0.8.1

- Minor improvements and bug fixes on polygon building inference;
- Bug fixes on mask builder;
- Performance improvement on mask builder using coco format;

# Version 0.8.0

- Added inference features;
- Improved polygon inference;

# Version 0.7.2

- Changed the versions of pytorch and torchvision.

# Version 0.7.1

- Added MANIFEST.in to include missing yml on pypi packaging.

# Version 0.7.0

- Bug fix on loss sync;
- Custom models from Frame Field implementation (to compare training results);
- New HRNet-OCR-W48 backbone;
- Fixed bugs on new versions of pytorch-lightning;
- Build mask from COCO dataset format;

# Version 0.6.0

- Polygon inference
- Unittests to Polygon inference;
- Bug fixes warmup callback (invalid signature on method);
- FrameFieldResultCallback renamed to FrameFieldOverlayedResultCallback;
- New implementation of FrameFieldResultCallback;
- Invalid mask handling (frame field training mask with only polygon mask and empty vertex and boundary masks);
- Added multiple schedulers option;
- Added IoU 10, 25, 50, 75 and 90;
- Added GPU augmentation using kornia;

# Version 0.5.1

- Bug fixes when inputs are RGBA images;
- Bug fixes on frame field model with models other than U-Net;
- Bug fixes on FrameFieldResultCallback (all black image fixed).

# Version 0.5.0

- Added frame field training image visualization callback.

# Version 0.4.1

Bug fixes on missing entrypoints and mask process execution.

# Version 0.4

## Polygoniztion by Frame Field Learning features

- FrameField dataset
- FrameField Learning
- Polygonization

# Version 0.3.2

Bug fixes on image callback when Pytorch Lightning DDP is used.

# Version 0.3.1

Bug fixes when Pytorch Lightning DDP is used.

# Version 0.3.0

- Custom metric option in the model config;
- pytorch_toolbelt added as required package. This enables usage of the models, losses and metrics in the training;
- Added the option of setting a limit of rows to be read in the csv dataset;
- Added the option of setting a root_dir to the dataset. This root_dir will be concatenated to the entry in the csv dataset before loading the image;
- Bug fixes on image_callback;

# Version 0.2.1

Fixes relative path bug on dataset

# Version 0.2.0

## New custom callbacks:

- ImageSegmentationResultCallback: Callback that logs the results of the training on TensorBoard and on saved files; and
- WarmupCallback: Applies freeze weight on encoder during callback epochs and then unfreezes the weights after the warmup epochs.

## Metrics added to Segmentation Model:

- Accuracy;
- Precision;
- Recall; and
- Jaccard Index (IoU).

# Version 0.1.4

First version of metrics added.

Bug fixes on dataset reading with prefix path.

# Version 0.1.3

Bug fix on entry points and --config-dir syntax.

# Version 0.1.2

Bug fix on Python's version.

# Minor bug fix

Bug fix.

# First Release

Framework based on Pytorch, Pytorch Lightning, segmentation_models.pytorch and hydra to train semantic segmentation models using yaml config files.
