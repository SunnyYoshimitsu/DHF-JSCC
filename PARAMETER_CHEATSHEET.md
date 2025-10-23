# 🎯 Architecture Parameters Cheat Sheet

## Quick Reference: What Each Parameter Does

### 1. **encoder_layers** (1-6, default 3)
```
Purpose: Number of convolutional stages in compression
Impact:  More layers = Deeper feature extraction = Better compression quality
Cost:    +20-30% GPU memory per layer

Fast (2):        Medium (3):      High Quality (4+):
├─ 128×128       ├─ 128×128       ├─ 128×128
├─ 64×64         ├─ 64×64         ├─ 64×64
└─ 32×32         ├─ 32×32         ├─ 32×32
                 └─ 16×16         ├─ 16×16
                                  └─ 8×8
                 Inference: ~50ms Inference: ~200ms
```

---

### 2. **decoder_layers** (1-6, default 3)
```
Purpose: Mirror of encoder - reconstructs image from latent codes
Best Practice: Keep = encoder_layers for symmetric architecture
Can use different values for asymmetric designs
```

---

### 3. **filter_base** (64-512, default 256)
```
Purpose: Number of convolutional filters in each layer = Network width
Scales Everything: Model size, quality, memory, speed

64 filters    256 filters (2x)   512 filters (4x)
├─ 10-20 MB   ├─ 50-100 MB       ├─ 200-400 MB
├─ Fast       ├─ Balanced        ├─ Slow
└─ Low quality└─ Good quality    └─ Best quality

Memory scales as: O(filters²) ≈ 4-8x per doubling
```

---

### 4. **latent_channels** (32-256, default 128)
```
Purpose: Dimensionality of compressed representation = Compression bottleneck
Effect: Lower = More compression, Higher = Better quality

         32 channels     128 channels    192 channels
         ├─ 8× compress  ├─ 4× compress  ├─ 3× compress
         ├─ Low quality  ├─ Balanced     └─ High quality
         └─ Tiny model   └─ Medium model
```

---

### 5. **kernel_size** (3, 5, or 7)
```
Purpose: Size of convolutional filter = Receptive field size

Kernel 3×3:           Kernel 5×5 (default):  Kernel 7×7:
├─ 1 pixel context    ├─ 2-3 pixel context  ├─ 3-4 pixel context
├─ Fast (1.0x)        ├─ Medium (1.5x)       └─ Slow (2.0x)
├─ Best for edges     ├─ Balanced            └─ Best for textures
└─ Mobile            └─ Recommended
```

---

### 6. **hyper_layers** (1-3, default 2)
```
Purpose: Layers in entropy model = How adaptive is compression per image
Effect: Learns better bit allocation for different images

1 layer:              2 layers:           3 layers:
├─ Simple             ├─ Good             ├─ Complex
├─ Generic model      ├─ Adaptive         ├─ Very adaptive
└─ ~5% memory        └─ ~10% memory      └─ ~15% memory
                                         (Diminishing returns)
```

---

### 7. **activation** ('relu' or 'gdn')
```
Purpose: Non-linearity function in convolutions

relu (Rectified Linear):     gdn (Generalized Divisive Normalization):
├─ Simple & fast             ├─ Complex & slower
├─ ~10-20% faster inference  ├─ ~10-20% slower inference
├─ Less precise features     ├─ More precise features
├─ Good for: Real-time       ├─ Good for: High quality
└─ Mobile, edge              └─ Research, offline
```

---

### 8. **stride** (usually 2)
```
Purpose: Downsampling factor between layers
Standard: 2 (reduces spatial dimensions by 2× each layer)

With 4 layers: 256 → 128 → 64 → 32 → 16 pixels
              (2x)   (2x)  (2x) (2x) = 16× total

Why 2?: Optimal for image compression (standard practice)
```

---

### 9. **hyper_kernel_size** (3 or 5)
```
Purpose: Kernel size in entropy model (separate from main model)
Usually: Keep at 5 (or match kernel_size)
Effect: Minimal (only ~5% of parameters)
```

---

## 📊 Parameter Interaction Matrix

| Config | Speed | Quality | Memory | Use Case |
|--------|-------|---------|--------|----------|
| 2L, 64F, relu | ⚡⚡⚡ | ⭐⭐ | 10MB | Mobile/Edge |
| 2L, 128F, relu | ⚡⚡ | ⭐⭐⭐ | 20MB | Real-time |
| 3L, 256F, relu | ⚡ | ⭐⭐⭐⭐ | 80MB | Balanced |
| 3L, 256F, gdn | ⚡ | ⭐⭐⭐⭐⭐ | 80MB | Good quality |
| 4L, 512F, gdn | 🐢 | ⭐⭐⭐⭐⭐⭐ | 300MB | Research/Best |

---

## 🎛️ Configuration Presets

### **Fast Inference** (Real-time)
```yaml
encoder_layers: 2
decoder_layers: 2
filter_base: 128
latent_channels: 64
kernel_size: 3
activation: 'relu'
hyper_layers: 2
```
📊 Model Size: ~20MB | 🚀 Speed: ~30ms | 📈 Quality: 22-24 dB

---

### **Balanced** (Default, Good All-Around)
```yaml
encoder_layers: 3
decoder_layers: 3
filter_base: 256
latent_channels: 128
kernel_size: 5
activation: 'relu'
hyper_layers: 2
```
📊 Model Size: ~80MB | 🚀 Speed: ~80ms | 📈 Quality: 25-27 dB

---

### **High Quality** (Offline)
```yaml
encoder_layers: 4
decoder_layers: 4
filter_base: 512
latent_channels: 192
kernel_size: 5
activation: 'gdn'
hyper_layers: 3
```
📊 Model Size: ~300MB | 🚀 Speed: ~200ms | 📈 Quality: 28-30 dB

---

### **Mobile/Lightweight**
```yaml
encoder_layers: 2
decoder_layers: 2
filter_base: 64
latent_channels: 32
kernel_size: 3
activation: 'relu'
hyper_layers: 1
```
📊 Model Size: ~5MB | 🚀 Speed: ~20ms | 📈 Quality: 20-22 dB

---

## 🔧 How to Tune for Your Needs

### **Need more quality?**
1. Increase `filter_base` (256 → 384 → 512)
2. Increase `encoder_layers` (3 → 4)
3. Switch `activation` to 'gdn'
4. Increase `latent_channels` (128 → 192)

### **Need faster inference?**
1. Reduce `filter_base` (256 → 128)
2. Reduce `encoder_layers` (3 → 2)
3. Use `activation: 'relu'`
4. Reduce `kernel_size` (5 → 3)

### **Running out of GPU memory?**
1. Reduce `filter_base` (biggest impact)
2. Reduce `encoder_layers`
3. Reduce batch_size in config
4. Reduce `latent_channels`

---

## 💾 Memory Scaling

```
Base: 2L, 64F, 2H
│
├─ 2L, 256F, 2H ............ 4× filter_base = 8× memory
├─ 3L, 256F, 2H ............ +1 layer = +30% memory
├─ 2L, 64F, 3H ............. +1 hyper = +5% memory
├─ 2L, 256F, kernel=7 ...... Larger kernel = +2× memory
└─ 2L, 256F, 192channels ... More latent = +1.5× memory
```

**Example:**
- Start: 2L, 64F, 128 latent = 10MB
- Double filters: 2L, 128F, 128 latent = 40MB (4×)
- Add layer: 3L, 128F, 128 latent = 50MB (+30%)

---

## 📈 Quality vs Speed Trade-offs

```
Inference Time (ms)
    500 │
        │          High Quality
    400 │         (4L, 512F, gdn)
        │                ●
    300 │
        │
    200 │                     ●
        │                Balanced
    100 │            ●      (3L, 256F, gdn)
        │    ●
     50 │ ●  Fast
        │(2L,64F,relu)
        └────────────────────────────────
        20    22    24    26    28    30
                    PSNR (dB) →
```

---

## 🚀 Getting Started

1. **Start with Balanced preset** (3L, 256F, relu)
   - Good trade-off
   - ~80MB model
   - Edit config.yaml

2. **Try on your hardware**
   - Run training for 10 epochs
   - Check PSNR and inference time
   - Check GPU memory

3. **Adjust based on needs**
   - More quality? ↑ filter_base
   - More speed? ↓ encoder_layers
   - Out of memory? ↓ filter_base

4. **Final tuning**
   - Try different kernel_size
   - Try different activation

---

## 📋 Checklist: Edit config.yaml

- [ ] Set `encoder_layers` (2-4)
- [ ] Set `decoder_layers` (same as encoder)
- [ ] Set `filter_base` (128-512)
- [ ] Set `latent_channels` (64-192)
- [ ] Set `kernel_size` (3, 5, or 7)
- [ ] Set `activation` (relu or gdn)
- [ ] Set `epochs` (10-100)
- [ ] Set `train_batch_size` (2-8)
- [ ] Set `lambda` (rate-distortion trade-off)

Then run:
```bash
python main22.py --config config.yaml
```

✅ Done!
