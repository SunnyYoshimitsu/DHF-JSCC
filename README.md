# DHF-JSCC: Deep Hierarchical Fusion for Joint Source-Channel Coding

A deep learning-based distributed image compression framework that leverages side information for improved compression efficiency. This implementation supports multi-GPU training and includes both training and inference capabilities.

## Features

- **Distributed Compression**: Utilizes side information (stereo pairs) for enhanced compression
- **Multi-GPU Training**: DataParallel support for accelerated training on multiple GPUs
- **Rate-Distortion Optimization**: Balances compression rate and reconstruction quality
- **Multiple Datasets**: Support for KITTI and InStereo2K stereo datasets
- **Jupyter Notebook**: Interactive training and visualization notebook included

## Requirements

- Python 3.8+
- PyTorch 2.8.0+ with CUDA support
- torchvision
- numpy
- matplotlib
- tqdm
- pyyaml

## Installation

1. Clone the repository:
```bash
git clone https://github.com/SunnyYoshimitsu/DHF-JSCC.git
cd DHF-JSCC
```

2. Install dependencies:
```bash
pip install torch torchvision numpy matplotlib tqdm pyyaml
```

## Datasets

### KITTI Dataset
Download from: https://www.cvlibs.net/datasets/kitti/

### InStereo2K Dataset
Download from Baidu Netdisk: https://pan.baidu.com/s/1-QGEbj4Qnw6YxPTolvoHbg (code: a2a2)

## Usage

### Configuration

All operations (training, testing, inference) are controlled by a single configuration file:

```bash
config.yaml
```

See `README_CONFIGURATION.md` for detailed parameter documentation.

### Training

Train the model using:

```bash
python main22.py
```

Features:
- Automatic multi-GPU training with DataParallel
- Saves checkpoints every epoch
- Logs metrics and losses
- Configurable rate-distortion tradeoff via `lambda` parameter

### Testing & Evaluation

Run inference and evaluate metrics on the test set:

```bash
# Auto-detect latest checkpoint
python run_test.py

# Or specify config and checkpoint explicitly
python run_test.py --config config.yaml --checkpoint checkpoints/11_1/pth/epoch_0049_psnr_25.66dB.pth
```

Outputs:
- CSV file with per-image metrics (PSNR, MS-SSIM)
- Summary statistics (mean, std, min, max)
- Results saved to: `outputs/[date]/test_results/`

### Inference (Generate Comparison Images)

Generate side-by-side original vs reconstructed comparison images:

```bash
# Default: uses config.yaml, saves to outputs/11_1/images/
python run_inference.py

# Or specify custom output directory
python run_inference.py --config config.yaml --output ./outputs/custom_results/
```

Outputs:
- PNG images showing original (left) and reconstructed (right) side-by-side
- Saves to: `outputs/11_1/images/` (default)
- One image per test sample

### Jupyter Notebook

For interactive training and visualization:

```bash
jupyter notebook DHF-JSCC.IPYNB
```

### Multi-GPU Training

Automatic detection and use of available GPUs:

```bash
# If 2 GPUs available, DataParallel automatically distributes batches
python main22.py
```

Set `cuda: false` in `config.yaml` to use CPU only.

## Project Structure

```
DHF-JSCC/
├── main22.py                        # Main training script
├── run_test.py                      # Testing/evaluation script
├── run_inference.py                 # Inference script (generates comparison images)
├── config.yaml                      # Single configuration file for all operations
├── README.md                        # This file
├── README_CONFIGURATION.md          # Detailed configuration and usage guide
├── model_d_fusion2_configurable.py  # Configurable DHF-JSCC model architecture
├── hyperfusion_2.py                 # Hyperprior fusion components
├── entropy_model.py                 # Entropy modeling
├── gaussian_entropy_model.py        # Gaussian entropy model
├── conditional_entropy_model.py     # Conditional entropy model
├── channel.py                       # Channel modeling
├── balle2017/                       # Baseline compression models
├── dataset/                         # Dataset loaders
│   ├── PairKitti.py
│   ├── InStereo2K.py
│   └── data_paths/
├── checkpoints/                     # Saved model checkpoints
├── outputs/                         # Training outputs and results
│   └── 11_1/
│       └── images/                  # Inference comparison images
├── paper_figures/                   # Evaluation results
│   └── DHF-JSCC_KITTI_Evaluation_FIXED.xlsx
└── DHF-JSCC.IPYNB                  # Jupyter notebook
```

## Key Modifications

- Added DataParallel support for multi-GPU training
- Improved checkpoint saving/loading with model unwrapping
- Enhanced configuration management
- Added comprehensive logging and monitoring scripts

## Results & Evaluation

The model achieves competitive PSNR and MS-SSIM metrics on stereo image compression tasks, with significant improvements when leveraging side information.

<img width="256" height="128" alt="DHF-JSCC Comparison" src="https://github.com/user-attachments/assets/26128943-58c3-4953-938d-4d73acca0e12" />

### Comprehensive Evaluation Results

Detailed evaluation results are available in the Excel workbook with embedded graphs:

📊 **`paper_figures/DHF-JSCC_KITTI_Evaluation.xlsx`**

This workbook contains 6 evaluation graphs with data tables:

1. **PSNR vs Compression Ratio (KITTI)**
   - Compression Ratio range: 0.02 - 0.08
   - PSNR range: 20 - 30 dB
   - Comparison: DHF-JSCC vs JSCC Baseline vs Ballé et al. 2017
   - Also includes DHF-JSCC only view without baselines

2. **PSNR vs Channel SNR - CSNR (KITTI)**
   - Channel SNR range: 0 - 10 dB
   - PSNR range: 20 - 30 dB
   - Demonstrates robustness to channel noise
   - Baseline comparison included

3. **MS-SSIM vs Channel SNR - CSNR (KITTI)**
   - Channel SNR range: 0 - 10 dB
   - MS-SSIM range: 0.9 - 1.0
   - Evaluates perceptual quality metrics
   - Shows consistency with PSNR improvements

4. **Data Reference Sheet**
   - All raw data points for reproducibility
   - Supports further analysis and research

Each evaluation includes:
- ✅ Embedded graphs with proper axis labels and ranges
- ✅ Data tables with all metric points  
- ✅ Baseline method comparisons (JSCC, Ballé 2017)
- ✅ DHF-JSCC only views for clarity
- ✅ Publication-ready formatting

## Citation

If you use this code, please cite the original DHF-JSCC paper and acknowledge the modifications for multi-GPU support and configurable architecture.
