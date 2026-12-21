# Federated Learning for Medical Image Segmentation

Compare federated learning algorithms (FedAvg, FedProx, FedOptimizer) and segmentation models (UNet, DeepLabV3, FCN) on the EBHI-SEG dataset.

## Setup

```bash
# Create environment
conda env create -f environment.yml
conda activate federated_learning

# Download dataset to ./data/EBHI-SEG/
# https://figshare.com/articles/dataset/EBHI-SEG/21540159
```

## Quick Start

### Baseline: Centralized Training
```bash
python main.py --mode centralized --model_type unet --epochs 30
```

### Federated Training: Compare Models
```bash
python main.py --mode federated --model_type unet --fl_rounds 20
python main.py --mode federated --model_type deeplab --fl_rounds 20
python main.py --mode federated --model_type fcn --fl_rounds 20
```

### Federated Training: Compare Algorithms
```bash
python main.py --mode federated --model_type unet --fl_algorithm fedavg --fl_rounds 20
python main.py --mode federated --model_type unet --fl_algorithm fedprox --fl_rounds 20
python main.py --mode federated --model_type unet --fl_algorithm fedoptimizer --fl_rounds 20
```

### Non-IID vs IID Data Distribution
```bash
# Non-IID: Each hospital specializes in one tissue class
python main.py --mode federated --partition by_class --fl_rounds 20

# IID: Random distribution across hospitals
python main.py --mode federated --partition random --n_clients 6 --fl_rounds 20
```

### IID Classification: Two Pretrained Models

Compare **ResNet-50** and **DenseNet-121**, both initialized with ImageNet
weights and a new six-class classification head. These names work for both
centralized and federated classification; they are not segmentation options.

```bash
python main.py --task classification --mode federated \
  --model_type resnet50 --pretrained --freeze_layers none \
  --partition random --n_clients 6 --seed 42 \
  --fl_algorithm fedavg --fl_rounds 20 --local_epochs 3 \
  --output_dir outputs/classification_iid_resnet50

python main.py --task classification --mode federated \
  --model_type densenet121 --pretrained --freeze_layers none \
  --partition random --n_clients 6 --seed 42 \
  --fl_algorithm fedavg --fl_rounds 20 --local_epochs 3 \
  --output_dir outputs/classification_iid_densenet121
```

Both runs use the same seed, data split, client partition, and training settings.
The random IID partition gives client sample counts differing by at most one,
but does not enforce identical class ratios. Separate output directories keep
the models' checkpoints and histories from overwriting each other.

Pretrained weights are downloaded on first use. `--freeze_layers none` fine-tunes
all parameters; `backbone` trains only the new classification head; `early`
freezes the stem and first two residual/dense blocks (including DenseNet's
following transitions). `--no-pretrained` is available for scratch-training
controls, but is not used in this comparison.

For compatibility, classification still accepts `deeplab` and `fcn` as aliases
for ResNet-50, and `unet` selects the small custom CNN. Those three names do not
represent three distinct classification architectures.

### Run Both Models with FedAvg and FedProx

Run all four pretrained IID experiments sequentially:

```bash
python run_classification_experiments.py \
  --fl_rounds 20 --local_epochs 3 --n_clients 6 --seed 42 \
  --output_dir outputs/classification_iid
```

The runner compares ResNet-50 and DenseNet-121 with FedAvg and FedProx, using
all clients each round and fine-tuning all parameters. Shared configuration
comes from `configs/config.yaml`; use `--config` for a different file.
Optional overrides include `--data_root`, `--batch_size`, `--learning_rate`,
`--mu` (FedProx coefficient), and `--device`. Restrict the matrix with
`--models resnet50` or `--algorithms fedprox`. A failed run stops the runner.

Every federated classification run (including direct `main.py` runs) prints
each client's sample count, share of all training data, and per-class counts
and percentages **before training**. It also saves:

- `client_distribution.png`: 100% stacked bars, one per client, colored by
  tissue class; labels include client sample counts.
- `client_distribution.json`: exact counts and proportions (fractions from
  0 to 1), including classes absent from a client.

The reports cover training samples only, not shared validation or test data.
They are printed once per experiment because client partitions do not change
between rounds. With the same seed/config, all four experiments have identical
client distributions; only the model and algorithm change.

Each combination has its own directory, for example
`outputs/classification_iid/resnet50_fedprox/federated_classification/`,
containing the distribution reports, `best_model.pt`, and `fl_history.json`.
Console output is also captured by the existing per-run training log.
Use a different `--output_dir` for a new batch to preserve previous results.

### NCT-CRC-HE Federated Classification

The classification pipeline also supports NCT-CRC-HE-100K. Class labels come
from its nine folder names: ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, and TUM.
Images are read from TIFF files directly inside each class folder. The
EBHI-SEG loader and its existing experiment runner remain available.

After extracting NCT-CRC-HE-100K to `data/NCT-CRC-HE-100K` and the linked
CRC-VAL-HE-7K set to `data/CRC-VAL-HE-7K`, run the model/algorithm matrix:

```bash
python run_nct_classification_experiments.py \
  --fl_rounds 20 --local_epochs 3 --n_clients 6 --dirichlet_alpha 0.3 \
  --output_dir outputs/nct_crc
```

The runner compares ResNet-50 and DenseNet-121 with FedAvg, FedProx, and
server-side FedAdam (selected as `fedoptimizer`). It uses all six clients per
round and fine-tunes ImageNet-pretrained weights. Each run gets a separate
directory under `outputs/nct_crc/alpha_0.3/`. Use `--models`, `--algorithms`,
`--validation_root`, or `--device` to adjust the matrix.

The default `dirichlet` partition samples each clinic's class proportions with
concentration `alpha=0.3`; smaller alpha generally creates more skewed clinics.
The seed, client count, alpha, and exact client distributions are saved with
each run. CRC-VAL-HE-7K is used for validation and checkpoint selection; a
class-stratified 15% held-out split from NCT-CRC-HE-100K is used for final test
metrics. This is a patch-level split, and patient independence is not
established by this code.

The NCT-CRC repository describes possible class-correlated color and image
processing artifacts, so high patch classification scores need cautious
interpretation. See the [dataset experiment notes](https://github.com/gmalivenko/NCT-CRC-HE-experiments).

### Classification Figures and Test Reports

Generate reports for completed IID experiments **without retraining**:

```bash
KMP_DUPLICATE_LIB_OK=TRUE python generate_classification_report.py \
  --runs_dir outputs/classification_iid --device auto
```

The default destination is `outputs/classification_iid/paper_figures/`.
Each experiment gets count and row-normalized test confusion matrices,
per-class precision/recall/F1 bars, validation curves, metrics JSON/CSV, and
test predictions with image paths. The parent directory contains combined
validation curves, test metric comparison bars, and a comparison CSV.
All figures are exported as 300-DPI PNG and vector PDF.

The script loads the existing best checkpoints with `pretrained=False`
(no weight download), reconstructs the original split from `run_config.json`
or the single historical run log, and leaves checkpoints/histories untouched.
The original image collection and ordering must remain unchanged to reproduce
historical splits. Multiple historical logs without a saved config are rejected
as ambiguous.

**Historical metric caveat:** older validation/test logs averaged metrics
across batches, including macro-F1; that is not dataset-level macro-F1.
Historical curves retain those values and are explicitly labeled. New test
reports recompute accuracy, macro-F1, and sample-weighted cross-entropy over
the entire test set. Thus their numbers can differ from old logs. Existing
checkpoints remain the ones selected by the original validation criterion;
we cannot retroactively select a different round without its checkpoint.

Future federated classification runs automatically save figures under
`federated_classification/figures/`, a run config, and per-round `train_loss`.
This training curve is the sample-weighted mean local cross-entropy over
selected clients and local epochs, **excluding** the FedProx penalty. It is
not the global model's loss on a fixed training set. Validation and checkpoint
selection now use dataset-level metrics. Old runs did not record training
loss, so it cannot be recovered or plotted from their histories.

These remain image-level evaluations with patient independence unverified.
Single-run bars do not represent confidence intervals or multi-seed uncertainty.

## Configuration

Edit `configs/config.yaml`:
```yaml
model_type: "unet"           # unet | deeplab | fcn
fl_algorithm: "fedavg"       # fedavg | fedprox | fedoptimizer
partition_strategy: "by_class"  # by_class (non-IID) | random (IID)
fl_rounds: 20
local_epochs: 3
batch_size: 16
learning_rate: 0.001
device: "auto"               # auto | cpu | cuda | mps
```

## Results

Results saved to `outputs/{centralized,federated}/`:
- `best_model.pt` — best checkpoint
- `history.json` or `fl_history.json` — metrics per epoch/round
- Training curves and inference visualizations

## Inference
```bash
python inference.py --checkpoint outputs/federated/best_model.pt --n_samples 32
```

## Models

| Model | Params | Use Case |
|-------|--------|----------|
| UNet | ~1.9M | Lightweight, medical images |
| DeepLabV3 | ~39M | SOTA semantic segmentation |
| FCN | ~35M | Classic baseline |

## Algorithms

| Algorithm | Method | Best For |
|-----------|--------|----------|
| FedAvg | Weighted averaging | Baseline |
| FedProx | Proximal regularization | Non-IID data |
| FedOptimizer | Server-side Adam | Fast convergence |

## References

- FedAvg: [McMahan et al., 2017](https://arxiv.org/abs/1602.05629)
- FedProx: [Li et al., 2020](https://arxiv.org/abs/1907.02745)
- FedOptimizer: [Reddi et al., 2020](https://arxiv.org/abs/2003.00295)
