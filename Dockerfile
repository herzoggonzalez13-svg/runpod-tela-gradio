FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/workspace/hf_cache \
    PATH="/opt/tela:${PATH}" \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    ffmpeg \
    libgomp1 \
    python3-pip \
    && pip3 install --no-cache-dir --break-system-packages gradio huggingface_hub \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/tela
RUN curl -L https://github.com/sfumato-ai/tela/releases/latest/download/tela-linux-x86_64.tar.gz -o tela.tar.gz \
    && tar -xzf tela.tar.gz \
    && rm tela.tar.gz \
    && chmod +x /opt/tela/*

COPY app.py /opt/tela/app.py

WORKDIR /workspace
EXPOSE 7860

CMD ["python3", "/opt/tela/app.py"]
