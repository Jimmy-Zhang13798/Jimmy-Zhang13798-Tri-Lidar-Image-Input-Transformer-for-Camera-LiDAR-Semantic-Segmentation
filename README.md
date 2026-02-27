# Tri-Lidar Image Input Transformer for Camera-LiDAR Semantic Segmentation

Official codebase for **Tri-Lidar Image Input Transformer for Camera-LiDAR Semantic Segmentation**.

This project performs semantic segmentation from synchronized camera RGB images and LiDAR-derived tri-image inputs.  
Instead of raw point clouds or `.pkl` projection files, the LiDAR branch directly consumes three rasterized Ouster-style images:

- `range`
- `reflectivity`
- `signal`

These three single-channel images are resized and concatenated as a 3-channel LiDAR tensor before entering the network.

## Highlights

- Direct support for **tri-image LiDAR input** (`range/reflectivity/signal`)
- Camera-LiDAR fusion with transformer backbone (CLFT) and CNN baseline (CLFCN)
- Unified dataloader for RGB, annotation, and tri-LiDAR channels
- Automatic split generation from dataset folder when split files are missing
- Compatible with modality-specific training/evaluation:
  - `rgb`
  - `lidar`
  - `cross_fusion`

## Method Overview

### Tri-LiDAR image representation

Given one LiDAR scan, we build three 2D images:

- `X := range image`
- `Y := reflectivity image`
- `Z := signal image`

Then the pipeline applies:

```python
X = transforms.Resize((img_size, img_size))(X)
Y = transforms.Resize((img_size, img_size))(Y)
Z = transforms.Resize((img_size, img_size))(Z)

X = TF.to_tensor(np.array(X))
Y = TF.to_tensor(np.array(Y))
Z = TF.to_tensor(np.array(Z))

lid_images = torch.cat((X, Y, Z), 0)
```

This produces a LiDAR tensor with RGB-like shape (`3 x H x W`), making it convenient for existing vision backbones.

### Training modalities

- `rgb`: camera-only segmentation branch
- `lidar`: tri-image LiDAR-only segmentation branch
- `cross_fusion`: camera + LiDAR fusion branch

## Repository Structure

```text
my_code_clft/
  clft/                     # CLFT model components
  model_path/               # pretrained checkpoints (optional)
  tools/
    dataset.py              # main dataloader (tri-lidar enabled)
    trainer.py
    tester.py
  utils/
    lidar_process.py        # lidar image matching/loading logic
    data_augment.py
    split_utils.py          # auto split generation
  train.py
  test.py
  config.json
  waymo_dataset/
```

## Dataset Format

Expected folder layout:

```text
waymo_dataset/
  train/
    RGB/
      pair_xxx__...jpg
    annotation/
      pair_xxx__..._mask.png
    Lidar/
      range/
        pair_xxx__...__range_img.png
      reflectivity/
        pair_xxx__...__reflectivity_img.png
      signal/
        pair_xxx__...__signal_img.png
```

### Naming rule

RGB, annotation, and LiDAR images are associated by a shared sample prefix (for example `pair_000201__t...`).  
The loader matches channel images under each LiDAR channel folder using that prefix.

## Environment

Use your own environment manager (`conda`, `venv`, etc.).  
An example environment file is provided:

- `clft_py39_torch21_env.yml`

## Configuration

Main settings are in `config.json`.

Important keys:

- `General.batch_size`, `General.epochs`, `General.model_path`
- `Dataset.transforms.resize`
- `Dataset.transforms.image_mean`, `Dataset.transforms.image_std`
- Optional LiDAR channel order:
  - `Dataset.lidar_channel_dirs` (default: `["range", "reflectivity", "signal"]`)

## Train

### CLFT

```bash
python3 train.py -bb clft -m cross_fusion
```

### CLFCN

```bash
python3 train.py -bb clfcn -m cross_fusion
```

Optional custom split paths:

```bash
python3 train.py -bb clft -m cross_fusion \
  --train_split ./waymo_dataset/splits_clft/train_all.txt \
  --val_split ./waymo_dataset/splits_clft/early_stop_valid.txt
```

If split files do not exist, they are generated automatically from `waymo_dataset/train/RGB`.

## Test

```bash
python3 test.py -bb clft -m cross_fusion
```

Or with explicit split file:

```bash
python3 test.py -bb clft -m cross_fusion -p ./waymo_dataset/splits_clft/test_all.txt
```

If the test split file is missing, it is auto-generated.

## Pretrained Weights

Model weight placeholders and notes:

- `model_path/clft/README.md`
- `model_path/clfcn/README.md`

Set checkpoint path in:

- `config.json` -> `General.model_path`

## Outputs

- Logs/checkpoints are stored under:
  - `logs/rgb/`
  - `logs/lidar/`
  - `logs/fusion/`
- Segmentation visual outputs (for visual scripts) are stored under `output/`.

## Notes

- Current visual demo scripts (`visual_run_my_up.py`, `visual_run_down.py`) may still contain old path assumptions in some branches.
- Core train/test dataloader path resolution is tri-lidar compatible.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{tri_lidar_image_input_transformer_2026,
  title   = {Tri-Lidar Image Input Transformer for Camera-LiDAR Semantic Segmentation},
  author  = {Anonymous},
  journal = {Under Review},
  year    = {2026}
}
```

## License

Please follow your project/repository license policy.
