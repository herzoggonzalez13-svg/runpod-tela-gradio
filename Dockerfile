FROM ghcr.io/nightfall93/runpod-comfyui-minimax-h3:cuda13-ada

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TELA_MODELS=/workspace/tela_models

WORKDIR /opt/tela

RUN pip install --no-cache-dir --upgrade gradio huggingface_hub numpy safetensors

COPY quant_vae.py /opt/tela/quant_vae.py
COPY app.py /opt/tela/app.py
COPY start.sh /opt/tela/start.sh

RUN chmod +x /opt/tela/start.sh

EXPOSE 7860
CMD ["/opt/tela/start.sh"]
