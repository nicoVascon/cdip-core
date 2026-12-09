# cdip-core

Shared building blocks for the **Compressed-Domain Image Processing (CDIP)** projects:
training helpers, TensorBoard logging, and Detectron2 training components.
Each CDIP paper repository depends on a pinned release of this package.

## Contents

| Module | Description |
|---|---|
| `cdip_core.utils.Generic_Functions` | `AverageMeter`, `EarlyStopping`, `progressbar`, `freeze_layers`, `make_data_parallel`, `plot_metrics` |
| `cdip_core.utils.TensorBoard_Functions` | TensorBoard logging (TensorFlow writer): experiment setup, scalars, images |
| `cdip_core.utils.Torch_TensorBoard_Functions` | TensorBoard logging (PyTorch `SummaryWriter`): scalars, images |
| `cdip_core.paths` | Configurable roots (`DATA`, `RESULTS`, `JPEGAI_VM`, ...) from `CDIP_<NAME>` variables or `cdip_paths.yaml`; `load_config` / `expand` for `${CDIP_<NAME>}` placeholders in JSON configs (`${CDIP_CONFIG_DIR}`: the config's own folder); `python -m cdip_core.paths` prints shell exports |
| `cdip_core.detection.detectron2.CustomTrainer` | Detectron2 `DefaultTrainer` with validation-loss hook, best checkpointing and prediction visualisation |
| `cdip_core.detection.detectron2.LossEvalHook` | Detectron2 hook computing validation loss |

## Paths

Copy `cdip_paths.example.yaml` to `cdip_paths.yaml` (repository root, any parent folder, or `~/.config/cdip/`)
and fill in your folders, or set `CDIP_<NAME>` environment variables (they take precedence).

## Installation

```bash
pip install "cdip-core @ git+https://github.com/nicoVascon/cdip-core@v0.3.0"
# for development (editable):
pip install -e .
```

`cdip_core.detection.detectron2` requires [cdip-detectron2](https://github.com/nicoVascon/cdip-detectron2)
(it uses `DatasetMapper_LatentRep`), which must be installed (`pip install -e cdip-detectron2`).
