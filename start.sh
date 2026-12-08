#!/usr/bin/env bash
set -e

mkdir -p /workspace/tela_models/vae /workspace/tela_models/loras /workspace/outputs

# 1. Descargar modelo principal MiniMax-H3-INT4 (dit, text_encoders, calibration) en la raiz de TELA_MODELS
if [ ! -f /workspace/tela_models/dit/minimax-h3-ref2va-int4.safetensors ]; then
    echo ">>> [1/3] Descargando MiniMax-H3-INT4 (~12 GB)..."
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='sfumato-ai/MiniMax-H3-INT4', local_dir='/workspace/tela_models')"
fi

# 2. Descargar VAE de video (fp16 encoder + decoder fallback)
if [ ! -f /workspace/tela_models/vae/minimax_h3_video_vae_fp16.safetensors ]; then
    echo ">>> [2/3] Descargando Video VAE..."
    python3 -c "
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
files = [f for f in api.list_repo_files('Comfy-Org/MiniMax-H3') if 'vae' in f.lower() and f.endswith('.safetensors')]
target = [f for f in files if 'video' in f.lower()] or files
hf_hub_download(repo_id='Comfy-Org/MiniMax-H3', filename=target[0], local_dir='/workspace/tela_models/vae')
"
    find /workspace/tela_models/vae -name "*.safetensors" -exec ln -sf {} /workspace/tela_models/vae/minimax_h3_video_vae_fp16.safetensors \;
    ln -sf /workspace/tela_models/vae/minimax_h3_video_vae_fp16.safetensors /workspace/tela_models/vae/minimax_h3_video_vae_int8_convrot.safetensors
fi

# 3. Descargar LoRA CodecOPSD para poda rapida (--ref-tokens codec)
if [ ! -f /workspace/tela_models/loras/codecopsd_minimax_h3_ref2va.safetensors ]; then
    echo ">>> [3/3] Descargando LoRA CodecOPSD..."
    python3 -c "
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
files = [f for f in api.list_repo_files('HikariDawn/CodecOPSD-H3-Ref2VA') if f.endswith('.safetensors')]
if files:
    hf_hub_download(repo_id='HikariDawn/CodecOPSD-H3-Ref2VA', filename=files[0], local_dir='/workspace/tela_models/loras')
"
    find /workspace/tela_models/loras -name "*codecopsd*.safetensors" -exec ln -sf {} /workspace/tela_models/loras/codecopsd_minimax_h3_ref2va.safetensors \;
fi

rm -rf /workspace/hf_cache
echo ">>> Todo listo. Iniciando Tela Web UI en puerto 7860..."
exec python3 /opt/tela/app.py
