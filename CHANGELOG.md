# Changelog

All notable changes to Ronin.jl. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.4.0] - 2026-12-21

### Added

- **`slim_model` and `slim_model_file`.** A trained forest keeps, in every
  leaf, the label of each training sample that reached it; prediction reads
  only the leaf's majority class. `slim_model` returns a copy without the
  stored labels and `slim_model_file` rewrites a model file that way. Output of
  `composite_QC` is identical. For a two-pass airborne model the files went
  from 8.2 GB to 1.2 GB and the memory to hold them from about 11 GB to 4 GB.
  Keep the full model for `print_tree`, `apply_tree_proba` and pruning.

### Changed

- **Inference uses the threads Julia was started with.** The convolution
  features of a sweep (`compute_convolution_features`) and random-forest
  probabilities (`predict_proba` / `apply_forest_proba` on a matrix) are now
  computed on all available threads; both take `max_threads` to limit that.
  Results are bit-for-bit the same for any number of threads. `composite_QC`
  on one airborne sweep went from 9.0 s to 3.4 s with 4 threads and 2.6 s
  with 8.
- `apply_forest_proba` on a matrix no longer allocates per row, and returns a
  `0 x n_labels` matrix for an empty input instead of raising an error.

## [1.3.0] - 2026-12-12

Includes the changes from 1.2.1, which was never registered.

### Added

- **P-3 reflectivity offset.** `apply_p3_dbz_offset!`, `p3_dbz_offset` and
  `infer_p3_aircraft` apply the NOAA P-3 tail-radar DBZ correction (default
  N42 +9 dB, N43 +5 dB, within 5.6 km) to CfRadial files in place. A corrected
  file is marked and is not corrected twice. The defaults are available as
  `Ronin.P3_DBZ_INNER_KM` and `Ronin.DEFAULT_P3_DBZ_OFFSETS`. (#52)
- **Offset on every layout `composite_QC` handles.** CfRadial 2 files have
  every `/sweep_NNNN` group corrected. Ragged-array (`n_points`) files and
  other unsupported layouts are skipped with a warning and return `false`
  instead of raising an error.
- **`workflow/00.5_dbzoffset.jl`**, an optional preprocessing step that
  writes offset-corrected copies of the training data. (#49)
- **`load_model` is exported.** (#46)

### Changed

- **Seeded training uses StableRNGs.** An integer seed (the pipeline uses
  `rng=50`) now creates a `StableRNG` instead of a `MersenneTwister`, for
  the forest and for each tree. The same seed and data now train the same
  model on every Julia version; with `MersenneTwister` the result changed
  between Julia 1.10 and 1.12 (#50). **Models trained with 1.3.0 differ from
  models trained with 1.2.x from the same seed.** Existing model files load
  and predict exactly as before. An `AbstractRNG` passed explicitly is still
  used as given. The validation-file pick and permutation importance still
  draw from the unseeded global generator.
- **Class order no longer follows hash order.** The forest took its class
  order from iterating a `Set`, and broke tied votes by iterating a `Dict`.
  Julia 1.13 changed hash order, which flipped the label of leaves with equal
  class counts. Classes are now sorted. For `0`/`1` and `Bool` labels this is
  the order Julia 1.10 to 1.12 already produced, so nothing changes there;
  on Julia 1.13 training now matches the earlier versions. (#50)
- `apply_p3_dbz_offset!` infers the aircraft from the file name only when
  `aircraft` is omitted. A directory such as `N42_N43_2022` no longer
  decides it. An explicit `aircraft` may still be a path.
- Compat widened: CategoricalArrays `0.10, 1` and MLJ `0.20` to `0.23`;
  ScikitLearnBase narrowed to `0.5`. (#47)
- Added `[compat]` entries for `Dates` and `StableRNGs`.

### Removed

- **`Images` dependency.** Nothing in Ronin used it; the window functions
  come from `ImageFiltering`. This also removes the ImageMagick errors
  printed when loading Ronin on Julia 1.13.

### Fixed

- `apply_p3_dbz_offset!` no longer throws `InexactError` when `DBZ` is
  stored as scaled integers that cannot hold the corrected values. The
  variable is repacked (`scale_factor` / `add_offset` recomputed) and nothing
  is clipped. Packing that already fits is left unchanged.
- `apply_p3_dbz_offset!` replaces the file only after every sweep is
  corrected, so a failure cannot leave a partly corrected, unmarked file.
- The P-3 offset was applied to the first ray only. (#52)
- **Convolution features no longer depend on the CPU.** (#51) The Gaussian
  kernels were normalised with `sum` on a Float32 array, which may group
  its additions by the CPU's vector width, so the weights differed by one
  unit in the last place between machines (and between Julia versions).
  The full-footprint weight behind the `_vfrac` features had the same
  problem. Both now use a fixed-order sum. **Gaussian features and some
  `_vfrac` features change in the last digits** (about 1e-6 for
  reflectivity): on which machines depends on how each one summed before.
  A gate with every neighbour valid now has a valid fraction of exactly 1.
  Existing models still work; on a benchmark set, 0.1% of gates changed
  probability and about 1 in 100,000 crossed the 0.5 threshold.

## [1.2.0] - 2026

First Julia General Registry release. Project.toml had been at `0.1.1` while
git tags ran ahead to `v1.0.0` / `v1.1.0`; this release reconciles
`Project.toml` to a number that reflects everything since the v1.1.0 tag and
adds the registry-readiness work needed for AutoMerge.

### Added

- **Convolution feature mode.** `task_mode = "convolution"`, with a kernel
  bank, `calculate_features_conv`, `compute_convolution_features`,
  `ConvolutionKernel`, `build_kernel_bank`, `get_convolution_feature_count`,
  `select_features`, `compute_rf_feature_importance`. Replaces the
  hand-crafted predictor file pattern as the recommended path.
- **Multi-pass cascade.** `train_multi_model`, `train_single_pass`,
  `regenerate_masks`, `generate_pass_masks`, `composite_prediction`,
  `composite_QC`. ModelConfig grows `met_probs`, `mask_names`,
  `selected_features`, per-pass `conv_variables`.
- **Met-prob-masked convolutions.** Optional. `masked_conv_variables`,
  `masked_conv_kernel_types`, `masked_conv_kernel_sizes`,
  `masked_conv_threshold`, `masked_conv_met_prob_field`. Currently
  experimental; may be revisited in a future release.
- **Hyperparameter sweep.** `run_hypertuning` over a `(n_trees, max_depth)`
  grid with AUC-ROC, HSS, F1, NMD/MD hit-rate metrics.
- **Pass-2 threshold sweep.** `sweep_pass2_met_probs` to tune
  `met_prob` cuts between cascade passes.
- **Permutation feature importance.** `compute_importance` with
  configurable `n_importance_repeats` and `importance_subsample_fraction`.
- **Dict-keyed config persistence (fixes #34).** `save_config(path, config)`
  writes one JLD2 key per ModelConfig field; `load_config(path)` reads the
  new format **or** legacy `save_object` files inline. Adding new fields to
  ModelConfig in the future no longer breaks existing config files.
  `migrate_model_config` is available as a one-shot upgrade utility.
- **Model file inspection.** `inspect_model_configuration`,
  `load_model_with_metadata`, `met_prob_histogram`, `compute_auc_roc`.
- **Validation-set splitting.** `split_training_testing_validation!`.
- **Workflow scripts.** `workflow/` directory with `00_config.jl`,
  `01_split_data.jl` … `06_qc.jl`, plus `run_workflow.jl` orchestrator.
  `run_workflow.jl` now auto-persists the in-memory ModelConfig to
  `model_config_<EXPERIMENT_NAME>.jld2` so inference / operational scripts
  can reload it without re-executing the workflow.
- **Convolution-mode evaluation API.** `run_evaluation`,
  `evaluate_model(::ModelConfig)`.
- **CI matrix on Julia 1.10 + 1.11.** Switched to
  `julia-actions/julia-runtest@v1` against the new `test/runtests.jl` /
  `unit_tests.jl` suite (1600+ lines of `@testset` coverage).

### Changed (non-breaking via deprecation shims)

The following v1.1.0 names continue to work but emit `Base.depwarn`:

- `process_single_file(...; REMOVE_LOW_NCP=)` → `REMOVE_LOW_SIG_QUALITY=`
- `calculate_features(...; REMOVE_LOW_NCP=)` → `REMOVE_LOW_SIG_QUALITY=`
- `make_config(; REMOVE_LOW_NCP=)` → `REMOVE_LOW_SIG_QUALITY=`
- `ModelConfig.REMOVE_LOW_NCP` field access (read and write) → forwards to
  `REMOVE_LOW_SIG_QUALITY` via `Base.getproperty` / `Base.setproperty!`

### Removed (breaking — no shim)

- `predict_with_model` removed entirely. Use `composite_prediction`,
  `run_evaluation`, or `QC_scan` depending on use case.
- `evaluate_model(::String, ::String, ::String)` 3-arg overload removed.
  Use `evaluate_model(::ModelConfig)`.
- Ghost exports `multipass_uncertain` and `error_characteristics` removed
  from the export list. Both pointed at undefined / commented-out
  functions and would `UndefVarError` if called, so this is a
  documentation-only correction.
- `BenchmarkTools` and `Documenter` no longer in the package's `[deps]`.
  BenchmarkTools was unused in `src/`; Documenter belongs in
  `docs/Project.toml`.

### Changed (breaking — type narrowing, generally absorbed by Julia auto-promotion)

- `ModelConfig.met_probs` field: `Vector{Tuple{Float64,Float64}}` →
  `Vector{Tuple{Float32,Float32}}`.
- `weight_matrixes` keyword: inner element type narrowed from
  `Float64` to `Float32` across `process_single_file` and
  `calculate_features`.
- `task_weights` and other Float64-typed internals migrated to Float32
  for memory / throughput.

### Fixed

- **#34** — Loading legacy ModelConfig JLD2 files no longer breaks every
  time a field is added to the struct. `load_config` handles both formats
  and returns a real, mutable `ModelConfig` so subsequent `setproperty!`
  calls (e.g. `config.task_paths = [...]`) work.
- `train_model` is exported again (function still existed but had been
  dropped from the export list in this development cycle).
- Documentation build: `docs/src/api.md` updated to match current API
  surface, removing references to functions removed in this release.
- Documentation deploy URL fixed: `irslushy/Ronin.jl` →
  `csu-tropical/Ronin.jl`.

### Tests

- `test/runtests.jl` is now a thin includer; the legacy 762-line script
  with `@assert` and benchmark-CFRadial dependencies is retired.
- `test/unit_tests.jl` covers RoninConstants, RoninFeatures, Core Ronin,
  DecisionTree, Training Pipeline, I/O, Reproducibility, Edge Cases,
  RoninConvolutions, model inspection, save_config / load_config, and
  the v1.1.0 deprecation shims. **741 assertions, 14 testsets, 0
  failures** locally and in CI on Julia 1.10 and 1.11.

[1.4.0]: https://github.com/csu-tropical/Ronin.jl/releases/tag/v1.4.0
[1.3.0]: https://github.com/csu-tropical/Ronin.jl/releases/tag/v1.3.0
[1.2.0]: https://github.com/csu-tropical/Ronin.jl/releases/tag/v1.2.0
