#!/bin/bash
# Training script for DHF-JSCC model with dated outputs

cd /home/past/sunny/DHF-JSCC

# Activate virtual environment (use .venv if it exists, otherwise base)
if [ -d ".venv" ]; then
    source .venv/bin/activate
else
    source activate base
fi

# Set CUDA device to GPU 1 (which has more available memory)
export CUDA_VISIBLE_DEVICES=1

# Get today's date
TODAY=$(date +"%m_%d")

echo "=========================================="
echo "🚀 DHF-JSCC Training"
echo "=========================================="
echo "📊 Date: $TODAY"
echo "🔧 GPU: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "📈 Epochs: 50"
echo "📦 Batch size: 4 (memory optimized)"
echo "💾 Output: outputs/results/$TODAY/"
echo "⚙️  Weights: checkpoints/$TODAY/ + outputs/results/$TODAY/"
echo "=========================================="
echo ""

# Run training
python main22.py --config config.yaml 2>&1 | tee training_dhf_jscc_${TODAY}.log

echo ""
echo "=========================================="
echo "✅ Training complete!"
echo "📁 Results saved to: outputs/results/$TODAY/"
echo "⚙️  Weights saved to:"
echo "   - checkpoints/$TODAY/pkl/"
echo "   - checkpoints/$TODAY/pth/"
echo "   - outputs/results/$TODAY/pkl/"
echo "   - outputs/results/$TODAY/pth/"
echo "=========================================="
