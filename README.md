# WRNet-Registration

This repository contains PyTorch code for 3D medical image registration experiments, with a focus on WRNet-style deformable registration on the LPBA40 dataset.

## Project Structure

```text
.
├── train_LPBA40.py              # Training entry point for LPBA40 registration
├── predict_lpba40.py            # Inference and evaluation on LPBA40
├── ANTs_Reg.py                  # ANTs-based registration helper script
├── models/                      # Registration networks, losses, metrics, and layers
├── utils/                       # Dataset loaders and utility functions
├── visual/                      # Visualization scripts
└── script/                      # Demo, plotting, preprocessing, and notebook utilities
```

## Environment

The code is written for Python and PyTorch. A typical environment includes:

- Python 3.8+
- PyTorch
- NumPy
- SimpleITK
- scikit-learn
- pandas
- matplotlib
- natsort
- tensorboardX

Install the main dependencies with:

```bash
pip install torch numpy SimpleITK scikit-learn pandas matplotlib natsort tensorboardX
```

If you use CUDA, install the PyTorch build that matches your CUDA version from the official PyTorch installation guide.

## Data Preparation

The LPBA40 paths are currently configured directly in the scripts. By default, `train_LPBA40.py` expects:

```text
/home/hzy/Projects/MICCAI-25/data/LPBA40/
├── fixed.nii.gz
├── train/
├── test/
└── label/
```

Before running the code on a new machine, update the dataset paths in `train_LPBA40.py` and `predict_lpba40.py` to match your local data directory.

## Training

Example command:

```bash
python train_LPBA40.py --cuda --gpu 0 --model WRNet --batch_size 1 --niter 100 --niter_decay 250
```

Important options:

- `--model`: registration model name, such as `WRNet`, `WiNet`, `RDP`, `Pivit`, or `PCNet`
- `--gpu`: CUDA device index
- `--batch_size`: training batch size
- `--lr`: initial learning rate
- `--save_freq`: checkpoint save interval

Training outputs are saved under `../Results_LPBA40/`.

## Evaluation

Run evaluation with one or more checkpoints:

```bash
python predict_lpba40.py \
  --gpu 0 \
  --atlas_file /path/to/LPBA40/fixed.nii.gz \
  --test_dir /path/to/LPBA40/test \
  --label_dir /path/to/LPBA40/label \
  --checkpoint_paths /path/to/checkpoint.pth
```

The evaluation script reports Dice, HD95, ASD, accuracy, recall, precision, and F1 scores, and saves warped images, labels, and deformation fields under the checkpoint result directory.

## Notes

- The scripts use cropped LPBA40 volumes with the slice range `8:152, 8:184, 8:152`.
- Some scripts contain absolute paths from the original experiment environment; update them before running.
- Model checkpoints and datasets are not included in this repository.

## Citation

If this code is useful for your research, please cite the corresponding paper or project once the citation information is available.
