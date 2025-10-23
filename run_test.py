#!/usr/bin/env python
"""
Test script for DHF-JSCC model
Saves results to outputs/[date]/test_results/
"""

import argparse
import os
import datetime
import numpy as np
import pandas as pd
import torch
import yaml
import PIL.Image as Image
from collections import OrderedDict
from torch.utils.data import DataLoader
from dataset.PairKitti import PairKitti
from dataset.InStereo2K import InStereo2K
import model_d_fusion2_configurable
from pytorch_msssim import ms_ssim
import math

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='config.yaml', help="configuration")
parser.add_argument('--checkpoint', type=str, help="checkpoint path to load")

def get_psnr(mse_value):
    """Calculate PSNR from MSE"""
    if mse_value <= 0:
        return float('inf')
    return 10 * math.log10(1.0 / mse_value)

def main(config, checkpoint_path):
    # Setup output directory with date
    date_str = datetime.datetime.now().strftime("%m_%d")
    test_output_dir = os.path.join(config['save_output_path'], date_str, 'test_results')
    os.makedirs(test_output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"Testing DHF-JSCC Model")
    print(f"{'='*80}")
    print(f"Date: {date_str}")
    print(f"Output directory: {test_output_dir}")
    print(f"{'='*80}\n")
    
    # Load config
    batch_size = config.get('train_batch_size', 4)
    
    # Load dataset
    print("Loading test dataset...")
    dataset_name = config['dataset_name']
    if dataset_name == 'KITTI':
        test_dataset = PairKitti(
            path=config['dataset_path'],
            set_type='test',
            resize=config['resize']
        )
    elif dataset_name == 'InStereo2K':
        test_dataset = InStereo2K(
            path=config['dataset_path'],
            set_type='test',
            resize=config['resize']
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=3)
    print(f"✅ Test dataset loaded: {len(test_dataset)} images\n")
    
    # Initialize model
    print("Creating model...")
    model = model_d_fusion2_configurable.ImageCodingConfigurable(config)
    print(f"✅ Model created with configuration:")
    print(f"   - Encoder layers: {config.get('encoder_layers', 3)}")
    print(f"   - Decoder layers: {config.get('decoder_layers', 3)}")
    print(f"   - Filter base: {config.get('filter_base', 256)}")
    print(f"   - Latent channels: {config.get('latent_channels', 128)}")
    print(f"   - Activation: {config.get('activation', 'relu')}\n")
    
    # Load checkpoint
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Checkpoint loaded\n")
    else:
        print(f"⚠️  No checkpoint found, using untrained model\n")
    
    # Move to GPU
    model = model.cuda() if config['cuda'] else model
    model.eval()
    
    # Test
    print(f"{'='*80}")
    print(f"Running test on {len(test_dataset)} images...")
    print(f"{'='*80}\n")
    
    results = []
    mse_loss = torch.nn.MSELoss()
    
    with torch.no_grad():
        for idx, batch in enumerate(test_loader):
            img_l, img_r, paths, indices = batch
            img_l = img_l.cuda() if config['cuda'] else img_l
            img_r = img_r.cuda() if config['cuda'] else img_r
            
            # Forward pass
            out_l, out_r = model(img_l, img_r)
            
            # Calculate metrics
            mse_l = mse_loss(img_l, out_l).item()
            mse_r = mse_loss(img_r, out_r).item()
            mse = (mse_l + mse_r) / 2
            psnr = get_psnr(mse)
            
            # Try to calculate MS-SSIM if possible
            try:
                msssim_l = ms_ssim(img_l.cpu(), out_l.cpu(), data_range=1.0, size_average=True, win_size=7)
                msssim_r = ms_ssim(img_r.cpu(), out_r.cpu(), data_range=1.0, size_average=True, win_size=7)
                msssim = (msssim_l + msssim_r) / 2
            except:
                msssim = 0.0
            
            results.append({
                'image_id': idx + 1,
                'mse': mse,
                'psnr': psnr,
                'msssim': msssim
            })
            
            # Print progress
            if (idx + 1) % 50 == 0:
                print(f"  Processed {idx + 1}/{len(test_dataset)} images - PSNR: {psnr:.2f} dB, MS-SSIM: {msssim:.4f}")
    
    # Save results
    results_df = pd.DataFrame(results)
    
    # CSV results
    csv_path = os.path.join(test_output_dir, 'test_results.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"\n✅ Results saved to: {csv_path}")
    
    # Summary statistics
    avg_psnr = results_df['psnr'].mean()
    std_psnr = results_df['psnr'].std()
    avg_msssim = results_df['msssim'].mean()
    
    print(f"\n{'='*80}")
    print(f"Test Summary:")
    print(f"{'='*80}")
    print(f"Total images tested: {len(results)}")
    print(f"Average PSNR: {avg_psnr:.2f} dB (±{std_psnr:.2f})")
    print(f"Average MS-SSIM: {avg_msssim:.4f}")
    print(f"Min PSNR: {results_df['psnr'].min():.2f} dB")
    print(f"Max PSNR: {results_df['psnr'].max():.2f} dB")
    print(f"{'='*80}\n")
    
    # Save summary
    summary_path = os.path.join(test_output_dir, 'summary.txt')
    with open(summary_path, 'w') as f:
        f.write(f"Test Results Summary\n")
        f.write(f"Date: {date_str}\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"\nResults:\n")
        f.write(f"Total images tested: {len(results)}\n")
        f.write(f"Average PSNR: {avg_psnr:.2f} dB (±{std_psnr:.2f})\n")
        f.write(f"Average MS-SSIM: {avg_msssim:.4f}\n")
        f.write(f"Min PSNR: {results_df['psnr'].min():.2f} dB\n")
        f.write(f"Max PSNR: {results_df['psnr'].max():.2f} dB\n")
    
    print(f"✅ Summary saved to: {summary_path}\n")

if __name__ == '__main__':
    args = parser.parse_args()
    with open(args.config, 'r') as stream:
        config = yaml.load(stream, Loader=yaml.FullLoader)
    
    # Find latest checkpoint if not specified
    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        # Find latest checkpoint from today's date
        date_str = datetime.datetime.now().strftime("%m_%d")
        checkpoint_dir = f"checkpoints/{date_str}/pth"
        if os.path.exists(checkpoint_dir):
            checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')])
            if checkpoints:
                checkpoint_path = os.path.join(checkpoint_dir, checkpoints[-1])
                print(f"Found checkpoint: {checkpoint_path}\n")
    
    main(config, checkpoint_path)
