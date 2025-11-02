#!/usr/bin/env python3#!/usr/bin/env python3

""""""

DHF-JSCC Model Inference ScriptDHF-JSCC Model Inference Script

Runs model on test set and creates original vs reconstructed comparisonsRuns the trained model on KITTI test set and saves output images

Uses config.yaml for all configurations"""

"""

import sys

import argparseimport os

import ossys.path.insert(0, '/home/past/sunny/DHF-JSCC-layers')

import sysos.chdir('/home/past/sunny/DHF-JSCC-layers')

import torch

import yamlimport torch

import numpy as npimport yaml

from PIL import Imageimport numpy as np

from torch.utils.data import DataLoaderfrom PIL import Image

import importlib.utilfrom torch.utils.data import DataLoader

from tqdm import tqdmimport importlib.util



def run_inference(config_path, output_dir):# Load modules

    """Run inference and save output images"""spec = importlib.util.spec_from_file_location("PairKitti", "/home/past/sunny/DHF-JSCC-layers/dataset/PairKitti.py")

    PairKitti_module = importlib.util.module_from_spec(spec)

    # Load configspec.loader.exec_module(PairKitti_module)

    print(f"\nLoading config: {config_path}")PairKitti = PairKitti_module.PairKitti

    with open(config_path, 'r') as f:

        config = yaml.safe_load(f)spec2 = importlib.util.spec_from_file_location("model_d_fusion2_configurable", "/home/past/sunny/DHF-JSCC-layers/model_d_fusion2_configurable.py")

    model_module = importlib.util.module_from_spec(spec2)

    print("=" * 80)spec2.loader.exec_module(model_module)

    print("DHF-JSCC Model Inference")model_d_fusion2_configurable = model_module

    print("=" * 80)

    print(f"Config: {config_path}")from tqdm import tqdm

    print(f"Output directory: {output_dir}")

    def run_inference(config_path, output_dir):

    # Load modules dynamically    """Run inference and save output images"""

    spec = importlib.util.spec_from_file_location("PairKitti", "./dataset/PairKitti.py")    

    PairKitti_module = importlib.util.module_from_spec(spec)    # Load config

    spec.loader.exec_module(PairKitti_module)    with open(config_path, 'r') as f:

    PairKitti = PairKitti_module.PairKitti        config = yaml.safe_load(f)

        

    spec2 = importlib.util.spec_from_file_location("model_d_fusion2_configurable", "./model_d_fusion2_configurable.py")    print("=" * 80)

    model_module = importlib.util.module_from_spec(spec2)    print("DHF-JSCC Model Inference")

    spec2.loader.exec_module(model_module)    print("=" * 80)

    model_d_fusion2_configurable = model_module    print(f"Config: {config_path}")

        print(f"Output directory: {output_dir}")

    # Create output directory    

    os.makedirs(output_dir, exist_ok=True)    # Create output directory

        os.makedirs(output_dir, exist_ok=True)

    # Load dataset    

    print("\nLoading test dataset...")    # Load dataset

    resize = tuple(config['resize'])    print("\nLoading test dataset...")

    test_dataset = PairKitti(path='.', set_type='test', resize=resize)    path = '.'

    test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=0)    resize = tuple(config['resize'])

    print(f"✅ Loaded {len(test_dataset)} test image pairs")    test_dataset = PairKitti(path=path, set_type='test', resize=resize)

        test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False, num_workers=0)

    # Initialize model    print(f"✅ Loaded {len(test_dataset)} test images")

    print("\nInitializing model...")    

    model = model_d_fusion2_configurable.ImageCodingConfigurable(config)    # Initialize model

        print("\nInitializing model...")

    # Load checkpoint    model = model_d_fusion2_configurable.ImageCodingConfigurable(config)

    checkpoint_dir = config.get('checkpoint_folder', '11_1')    

    checkpoint_path = f'./checkpoints/{checkpoint_dir}/pth'    # Load latest checkpoint from 10_22

        checkpoint_dir = './checkpoints/10_22/pth'

    if os.path.exists(checkpoint_path):    if os.path.exists(checkpoint_dir):

        checkpoints = sorted([f for f in os.listdir(checkpoint_path) if f.endswith('.pth')])        checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')])

        if checkpoints:        if checkpoints:

            latest_checkpoint = os.path.join(checkpoint_path, checkpoints[-1])            latest_checkpoint = os.path.join(checkpoint_dir, checkpoints[-1])

            print(f"Loading checkpoint: {latest_checkpoint}")            print(f"Loading checkpoint: {latest_checkpoint}")

            checkpoint = torch.load(latest_checkpoint, weights_only=False, map_location='cpu')            checkpoint = torch.load(latest_checkpoint, weights_only=False, map_location='cpu')

            model.load_state_dict(checkpoint['model_state_dict'])            model.load_state_dict(checkpoint['model_state_dict'])

            print(f"✅ Checkpoint loaded")            print(f"✅ Loaded checkpoint")

        else:        else:

            print("⚠️  No checkpoints found in checkpoint directory")            print("⚠️  No checkpoints found, using fresh model")

    else:    else:

        print(f"⚠️  Checkpoint directory not found: {checkpoint_path}")        print("⚠️  Checkpoint directory not found, using fresh model")

        

    # Move to GPU    # Move to GPU

    if config['cuda']:    if config['cuda']:

        model = model.cuda()        model = model.cuda()

        

    # Set to eval mode    # Set to eval mode

    model.eval()    model.eval()

        

    print(f"\nRunning inference on {len(test_loader)} test image pairs...")    print(f"\nRunning inference on {len(test_loader)} test images...")

    print("=" * 80)    print("=" * 80)

        

    # Run inference    # Run inference

    with torch.no_grad():    with torch.no_grad():

        for idx, (img, cor_img, paths, batch_idx) in enumerate(tqdm(test_loader, total=len(test_loader))):        for idx, (img, cor_img, paths, batch_idx) in enumerate(tqdm(test_loader, total=len(test_loader))):

                        

            # Move to GPU            # Move to GPU

            if config['cuda']:            if config['cuda']:

                img = img.cuda().float()                img = img.cuda().float()

                cor_img = cor_img.cuda().float()                cor_img = cor_img.cuda().float()

            else:            else:

                img = img.float()                img = img.float()

                cor_img = cor_img.float()                cor_img = cor_img.float()

                        

            # Forward pass            # Forward pass

            out_l, out_r = model(img, cor_img)            out_l, out_r = model(img, cor_img)

                        

            # Get original left image (128x128 from dataloader)            # Convert output to numpy

            original_img = img.squeeze(0).cpu().numpy()            output_img = out_l.squeeze(0).cpu().numpy()

            original_img = np.transpose(original_img, (1, 2, 0))  # CHW to HWC            output_img = np.transpose(output_img, (1, 2, 0))  # CHW to HWC

            original_img = np.clip(original_img * 255, 0, 255).astype(np.uint8)            output_img = np.clip(output_img * 255, 0, 255).astype(np.uint8)

                        

            # Get reconstructed left image            # Load original image for comparison

            reconstructed_img = out_l.squeeze(0).cpu().numpy()            original_img = Image.open(paths[0][0])

            reconstructed_img = np.transpose(reconstructed_img, (1, 2, 0))  # CHW to HWC            original_array = np.array(original_img.resize((128, 128)))

            reconstructed_img = np.clip(reconstructed_img * 255, 0, 255).astype(np.uint8)            

                        # Create side-by-side comparison

            # Create side-by-side comparison            if output_img.shape[2] == 3:

            comparison = np.hstack([original_img, reconstructed_img])                comparison = np.hstack([original_array, output_img])

                        else:

            # Save image                comparison = np.hstack([original_array, output_img])

            filename = f"result_{idx:04d}.png"            

            filepath = os.path.join(output_dir, filename)            # Save image

            Image.fromarray(comparison).save(filepath)            filename = f"result_{idx:04d}.png"

                filepath = os.path.join(output_dir, filename)

    print("\n" + "=" * 80)            Image.fromarray(comparison).save(filepath)

    print(f"✅ Inference complete!")            

    print(f"✅ {len(test_loader)} comparison images saved to: {output_dir}")            # Print info every 10 images

    print("\nImage Format:")            if (idx + 1) % 10 == 0:

    print("  Left side:  Original image (128×128)")                print(f"  Saved {idx + 1} / {len(test_loader)} images")

    print("  Right side: Model reconstructed (128×128)")    

    print("=" * 80 + "\n")    print("\n" + "=" * 80)

    print(f"✅ Inference complete!")

if __name__ == '__main__':    print(f"✅ {len(test_loader)} output images saved to: {output_dir}")

    parser = argparse.ArgumentParser(description="DHF-JSCC Model Inference")    print("=" * 80)

    parser.add_argument('--config', type=str, default='config.yaml',     

                       help='Path to config file (default: config.yaml)')    # List saved files

    parser.add_argument('--output', type=str, default='./outputs/11_1/images',    saved_files = sorted(os.listdir(output_dir))

                       help='Output directory for results (default: ./outputs/11_1/images)')    print(f"\nSaved files ({len(saved_files)}):")

        for f in saved_files[:10]:

    args = parser.parse_args()        fpath = os.path.join(output_dir, f)

            size_mb = os.path.getsize(fpath) / (1024 * 1024)

    # Change to script directory        print(f"  • {f} ({size_mb:.1f} MB)")

    script_dir = os.path.dirname(os.path.abspath(__file__))    if len(saved_files) > 10:

    os.chdir(script_dir)        print(f"  ... and {len(saved_files) - 10} more files")

    

    run_inference(args.config, args.output)if __name__ == '__main__':

    # Create output directory
    output_dir = './outputs/11_1/images'
    config_path = './config.yaml'
    
    print("\n" + "=" * 80)
    print("DHF-JSCC Model Inference Script")
    print("=" * 80)
    print(f"Output directory: {output_dir}")
    print("=" * 80 + "\n")
    
    run_inference(config_path, output_dir)
    
    print("\n✅ All done! Check results in:", output_dir)
