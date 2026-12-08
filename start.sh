#!/usr/bin/env bash
set -e

mkdir -p /workspace/tela_models/vae /workspace/tela_models/dit /workspace/tela_models/loras /workspace/outputs

VAE_INT8="/workspace/tela_models/vae/minimax_h3_video_vae_int8_convrot.safetensors"

# Si no existe como archivo regular (o es un enlace simbólico roto), genera el VAE INT8 real
if [ ! -f "$VAE_INT8" ] || [ -L "$VAE_INT8" ]; then
  rm -f "$VAE_INT8"
  if [ -f /opt/tela/quant_vae.py ]; then
    echo "[start.sh] Generando VAE INT8 real en $VAE_INT8..."
    python3 /opt/tela/quant_vae.py
  fi
fi

# Arranca Gradio en el puerto 7860 guardando log persistente en /workspace/gradio.log
exec python3 -u /opt/tela/app.py 2>&1 | tee -a /workspace/gradio.log
