FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HUB_DISABLE_XET=1
ENV HF_HOME=/workspace/hf_cache

# Dependencias del sistema, Python y FFmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    git \
    curl \
    ca-certificates \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Instalar Gradio y Hugging Face Hub saltando restricción PEP 668
RUN pip install --no-cache-dir --break-system-packages \
    gradio \
    "huggingface_hub[cli]"

# Instalar binario oficial de Tela (sfumato)
RUN curl -fsSL https://sfumato.ai/install.sh | sh || true
ENV PATH="/root/.local/bin:/opt/tela:${PATH}"

# Copiar la aplicación Gradio al contenedor
WORKDIR /opt/tela
COPY app.py /opt/tela/app.py

EXPOSE 7860

# Arranque inteligente: descarga pesos en /workspace solo si no existen, limpia caché y levanta Gradio
CMD ["bash", "-c", "mkdir -p /workspace/tela_models /workspace/outputs && if [ ! -d /workspace/tela_models/MiniMax-H3-INT4 ] || [ -z \"$(ls -A /workspace/tela_models/MiniMax-H3-INT4)\" ]; then echo '>>> Descargando MiniMax-H3-INT4 (~12 GB)...'; python3 -c \"from huggingface_hub import snapshot_download; snapshot_download(repo_id='sfumato-ai/MiniMax-H3-INT4', local_dir='/workspace/tela_models/MiniMax-H3-INT4')\" && rm -rf /workspace/hf_cache; fi && exec python3 /opt/tela/app.py"]
