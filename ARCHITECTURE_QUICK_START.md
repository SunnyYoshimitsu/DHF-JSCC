# Quick Start: Configurable Architecture

## TL;DR - Change Layers Easily

### Edit `config.yaml` to adjust architecture:

```yaml
# Architecture parameters - Layer configuration
encoder_layers: 3        # ← CHANGE THIS (1-6)
decoder_layers: 3        # ← CHANGE THIS (1-6)
hyper_layers: 2          # ← CHANGE THIS (1-3)
filter_base: 256         # ← CHANGE THIS (64-512)
latent_channels: 128     # ← CHANGE THIS (32-256)
kernel_size: 5           # ← CHANGE THIS (3, 5, or 7)
stride: 2                # Keep at 2
hyper_kernel_size: 5     # Usually same as kernel_size
activation: 'relu'       # or 'gdn'
```

## Common Configurations

### Fast Inference (Real-time)
```yaml
encoder_layers: 2
decoder_layers: 2
filter_base: 128
latent_channels: 64
kernel_size: 3
activation: 'relu'
```

### Balanced (Default)
```yaml
encoder_layers: 3
decoder_layers: 3
filter_base: 256
latent_channels: 128
kernel_size: 5
activation: 'relu'
```

### High Quality (Offline)
```yaml
encoder_layers: 4
decoder_layers: 4
filter_base: 512
latent_channels: 192
kernel_size: 5
activation: 'gdn'
```

### Mobile/Lightweight
```yaml
encoder_layers: 2
decoder_layers: 2
filter_base: 64
latent_channels: 32
kernel_size: 3
activation: 'relu'
```

## What Each Parameter Does

### **encoder_layers** (1-6 recommended: 2-4)
- **Purpose**: Number of convolutional layers in the encoder (compression stage)
- **Effect**: 
  - **Low (2)**: Fast inference, captures basic features, shallow compression
  - **High (4+)**: Slower, but extracts more complex features, better compression
- **Memory Impact**: Each layer ≈ +20-30% GPU memory
- **Quality**: More layers = better feature extraction = better quality
- **Trade-off**: Speed vs Quality

### **decoder_layers** (1-6 recommended: 2-4)
- **Purpose**: Number of convolutional layers in the decoder (decompression stage)
- **Effect**: Controls reconstruction quality after compression
- **Should match**: encoder_layers (if encoder has 4, decoder should have 4)
- **Asymmetry**: You CAN use different values, but usually kept equal
- **Memory Impact**: Each layer ≈ +20-30% GPU memory

### **hyper_layers** (1-3 recommended: 2-3)
- **Purpose**: Layers in the hyperprior network (learns entropy model)
- **Effect**: How well the model can adapt its bit allocation per image
- **Low (1)**: Simple entropy modeling, generic compression
- **High (3)**: Complex entropy modeling, adaptive per-image compression
- **Usually**: Keep at 2-3 for best results (diminishing returns after 3)
- **Memory Impact**: Smallest impact, usually ~5-10% GPU memory

### **filter_base** (64-512, typical: 128-512)
- **Purpose**: Number of convolutional filters in each layer
- **Effect**: Width of the neural network (how many feature maps)
- **Low (64-128)**: 
  - Tiny model (~5-20 MB)
  - Fast inference
  - Lower quality, simpler features
  - Good for mobile/edge
- **High (256-512)**:
  - Larger model (~50-400 MB)
  - Slower inference
  - Better quality, richer features
  - Good for offline/research
- **Scaling**: Each doubling ≈ 4-8x GPU memory increase
- **Quality**: Strong correlation with output quality

### **latent_channels** (32-256, typical: 64-192)
- **Purpose**: Dimensionality of the compressed latent representation
- **Effect**: "Bottleneck" of the compression
- **Lower values**:
  - More compression (fewer bits needed)
  - Faster encoding/decoding
  - Lower quality (more information discarded)
- **Higher values**:
  - Less compression (more bits needed)
  - Slower encoding/decoding
  - Better quality (more information preserved)
- **Relation to lambda**: Higher lambda = needs higher latent_channels for same quality
- **Trade-off**: Compression ratio vs Quality

### **kernel_size** (3, 5, or 7)
- **Purpose**: Size of the convolutional kernels (receptive field)
- **3×3 kernel**:
  - Fastest, smallest receptive field
  - Good for mobile/real-time
  - Limited context (sees nearby pixels only)
  - Better for edges, details
- **5×5 kernel** (default, balanced):
  - Medium receptive field
  - Good balance of speed/quality
  - Recommended for most use cases
- **7×7 kernel**:
  - Largest receptive field
  - Sees more global context
  - Slower, more memory
  - Better for textures, large structures
- **Memory Impact**: 5×5 = 1.5x memory of 3×3; 7×7 = 2x memory of 3×3

### **stride** (usually 2, rarely changed)
- **Purpose**: Downsampling factor (how much to reduce spatial dimensions)
- **Value of 2**: Each layer reduces H×W by 2× (standard in compression)
- **Why 2**: Optimal balance for image compression
- **Effect on layers**: 4 layers with stride 2 = 16× downsampling (256→16 pixels)
- **Usually**: Keep at 2 unless you have specific requirements

### **hyper_kernel_size** (usually 3, optionally 5)
- **Purpose**: Kernel size for hyperprior network (entropy model)
- **Usually**: Same as kernel_size or keep at 5
- **Effect**: Smaller = faster hyperprior, larger = better entropy estimation
- **Typical**: Use 3 for fast models, 5 for quality models

### **activation** ('relu' or 'gdn')
- **relu** (Rectified Linear Unit):
  - Simple, fast activation function
  - Good for mobile/real-time
  - Less precise feature extraction
  - ~10-20% faster inference
- **gdn** (Generalized Divisive Normalization):
  - More sophisticated, slower activation
  - Better feature extraction
  - Normalized responses (like batch norm)
  - Better quality, especially for high compression
  - Historically better for image compression

### Summary: Impact on Results

| Parameter | Speed ↓ | Quality ↑ | Memory ↑ |
|-----------|---------|-----------|----------|
| encoder_layers | +1 | ++ | ++ |
| decoder_layers | +1 | ++ | ++ |
| filter_base | +2 | ++ | +++ |
| latent_channels | 0 | ++ | + |
| kernel_size | +1 | ++ | + |
| activation | +1 | ++ | 0 |
| hyper_layers | 0 | + | 0 |

## Running Training

```bash
cd /home/past/sunny/DHF-JSCC-layers

# Edit config.yaml first to set your architecture

# Run training
python main22.py --config config.yaml
```

## See Your Configuration

When you start training, you'll see:
```
Creating model with configuration:
  - Encoder layers: 3
  - Decoder layers: 3
  - Hyper layers: 2
  - Filter base: 256
  - Latent channels: 128
  - Kernel size: 5
  - Activation: relu
```

This confirms your config is being used.

## Memory Issues?

**If you get "CUDA out of memory":**
1. Reduce `filter_base` (256 → 128)
2. Reduce `encoder_layers` (3 → 2)
3. Reduce batch size in config
4. Reduce `latent_channels`

**Examples:**
```yaml
# Current: Running out of memory
filter_base: 256
encoder_layers: 3

# Solution: Reduce both
filter_base: 128
encoder_layers: 2
```

## Want Better Quality?

**Increase these:**
- `filter_base`: 256 → 384 or 512
- `latent_channels`: 128 → 192
- `encoder_layers`: 3 → 4
- `kernel_size`: 5 → 7
- `activation`: relu → gdn

## Want Faster Inference?

**Reduce these:**
- `encoder_layers`: 3 → 2
- `filter_base`: 256 → 128
- `kernel_size`: 5 → 3
- `activation`: gdn → relu

## Model Size Estimates

| Config | Approx Size |
|--------|------------|
| 2L, 64F | ~5-10 MB |
| 2L, 128F | ~10-20 MB |
| 3L, 256F | ~50-100 MB |
| 4L, 512F | ~200-400 MB |

(F = filter_base, L = encoder_layers)

---

For detailed documentation, see: `CONFIGURABLE_ARCHITECTURE.md`
