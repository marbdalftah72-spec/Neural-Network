# Surface Crack Classification — Team Notebooks

Five notebooks under `notebooks/surface_crack_teams/` form one leakage-free pipeline for
binary surface-crack classification (`Non Cracked = 0`, `Cracked = 1`):

| Notebook | Role |
| --- | --- |
| `01_Data_and_Preprocessing.ipynb` | Shared data preparation, EDA, official split manifest |
| `02_Model1_FFNN.ipynb` | Feed-forward network baseline |
| `03_Model2_RNN.ipynb` | Row-sequence Bi-LSTM (64 rows x 192 features at 64x64) |
| `04_Model3_Custom_CNN.ipynb` | Custom CNN at 128x128 with train-only normalization/augmentation |
| `05_Model4_Pretrained_CNN.ipynb` | Pretrained ResNet18, threshold calibration, bootstrap CIs |

## Data protocol
- Official split from `Data_Preparation/split_manifest.csv`: train 66,114 / validation 14,055 / test 14,310.
- Normalization statistics come from the training split only.
- The dataset itself is not stored in this repository. Point the notebooks at it with
  environment variables: `DATA_ROOT` (default `Dataset/Original`) and
  `MANIFEST` (default `Data_Preparation/split_manifest.csv`).

## Run order
1. `01_Data_and_Preprocessing.ipynb` — builds the manifest and normalization stats.
2. Any of `02`-`05` — each model trains and evaluates against the same official split.

## Verify
```bash
python -m pytest tests/ -q
```
Structure tests use only the standard library.
