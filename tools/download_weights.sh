#!/usr/bin/env bash
# Base weights used by VideoAnydoor (the trained VideoAnydoor checkpoint itself is not released yet).
# Usage: bash tools/download_weights.sh [out_dir=pretrained] [--with-data-tools]
set -euo pipefail
OUT=${1:-pretrained}

# SDXL in-painting UNet + VAE + scheduler (only the fp16 files the code loads)
hf download diffusers/stable-diffusion-xl-1.0-inpainting-0.1 --local-dir "$OUT/sdxl-inpainting" \
  model_index.json scheduler/scheduler_config.json \
  unet/config.json unet/diffusion_pytorch_model.fp16.safetensors \
  vae/config.json vae/diffusion_pytorch_model.fp16.safetensors
# AnimateDiff SDXL motion modules
hf download guoyww/animatediff-motion-adapter-sdxl-beta --local-dir "$OUT/animatediff-motion-adapter-sdxl-beta" \
  config.json diffusion_pytorch_model.fp16.safetensors
# DINOv2 ViT-g/14 (ID extractor)
hf download facebook/dinov2-giant --local-dir "$OUT/dinov2-giant" config.json model.safetensors

if [[ "${2:-}" == "--with-data-tools" ]]; then
  # data preparation: SAM2.1 (automatic masks + video propagation) and CoTracker3 (point tracks)
  hf download facebook/sam2.1-hiera-large --local-dir "$OUT/sam2.1-hiera-large" \
    config.json model.safetensors preprocessor_config.json processor_config.json video_preprocessor_config.json
  hf download facebook/cotracker3 scaled_offline.pth --local-dir "$OUT/cotracker3"
fi
