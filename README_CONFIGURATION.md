# DHF-JSCC - Configuration & Testing Guide

This project uses a single configuration file `config.yaml` for all operations.

## Files

- **config.yaml** - Main configuration file for all parameters
- **run_test.py** - Run inference and evaluate metrics on test set
- **run_inference.py** - Generate inference results and comparison images
- **model_d_fusion2_configurable.py** - Model implementation
- **main22.py** - Training script

## Usage

### 1. Run Tests (Inference + Evaluation)
Runs inference on test set and calculates PSNR, MS-SSIM metrics:

```bash
# Use default config.yaml and auto-finds latest checkpoint
python run_test.py

# Or specify config explicitly
python run_test.py --config config.yaml

# Or specify a specific checkpoint
python run_test.py --config config.yaml --checkpoint checkpoints/11_1/pth/epoch_0049_psnr_25.66dB.pth
```

Results saved to: `outputs/[date]/test_results/`

### 2. Run Inference (Generate Comparison Images)
Creates side-by-side original vs reconstructed comparison images:

```bash
# Use default config.yaml and checkpoint folder
python run_inference.py

# Or specify config
python run_inference.py --config config.yaml

# Or specify both config and output directory
python run_inference.py --config config.yaml --output ./outputs/custom_run/images
```

Results saved to: `outputs/11_1/images/` (default) or custom directory

### 3. Train Model
Train using config.yaml parameters:

```bash
python main22.py
```

## Configuration (config.yaml)

All parameters are centralized in `config.yaml`:

- **Dataset**: dataset_name, dataset_path, resize
- **Model**: baseline_model, use_side_info, architecture layers, filters, channels
- **Training**: epochs, batch_size, learning_rate, lambda (rate-distortion), loss function
- **Paths**: save_output_path, checkpoint folder (set via config)
- **Testing**: cuda, verbose settings

## Output Structure

```
outputs/
├── 11_1/              # Default checkpoint folder
│   └── images/        # Inference comparison images
└── MM_DD/             # Test results by date
    └── test_results/  # PSNR, MS-SSIM metrics
```

checkpoints/
├── 11_1/              # Main checkpoint folder (from config)
│   ├── pth/           # Weights (.pth files)
│   └── pkl/           # Optimizer states (.pkl files)
└── ...

## Key Parameters in config.yaml

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `epochs` | 50 | Number of training epochs |
| `lambda` | 0.00003 | Rate-distortion tradeoff weight |
| `train_batch_size` | 4 | Batch size for training |
| `lr` | 0.0001 | Learning rate |
| `cuda` | True | Use GPU if available |
| `resize` | [128, 128] | Input image size |
| `encoder_layers` | 3 | Number of encoder conv layers |
| `decoder_layers` | 3 | Number of decoder conv layers |
| `filter_base` | 256 | Base number of filters |
| `latent_channels` | 128 | Latent space dimensionality |

## Notes

- All three scripts (run_test.py, run_inference.py, main22.py) read from `config.yaml`
- Checkpoint folder is determined by `checkpoint_folder` config parameter or detected from directory
- Test results include CSV with per-image metrics and summary statistics
- Inference images are saved as PNG with 50% reduction (side-by-side comparison)
