import os
import re
import subprocess
import time
import gradio as gr

MODELS_DIR = os.environ.get("TELA_MODELS", "/workspace/tela_models")
OUTPUTS_DIR = "/workspace/outputs"
DEFAULT_CKPT = os.path.join(MODELS_DIR, "dit", "minimax-h3-ref2va-int4.safetensors")
DEFAULT_FLAGS = (
    "--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref "
    "--quant attn=fp8 --quant attn-sparse=fp8 --ref-tokens codec --audio none"
)

os.makedirs(OUTPUTS_DIR, exist_ok=True)


def sanitize_filename(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "video").strip()).strip("_")
    return (slug[:32] or "video") + f"_{int(time.time())}.mp4"


def render_video(
    prompt: str,
    ref_images: list | None,
    width: int,
    height: int,
    frames: int,
    steps: int,
    cfg: float,
    extra_flags: str,
    checkpoint_path: str,
):
    if not prompt or not prompt.strip():
        yield None, None, "Error: escribe un prompt antes de generar."
        return

    ckpt = checkpoint_path.strip() if checkpoint_path and checkpoint_path.strip() else DEFAULT_CKPT
    out_file = os.path.join(OUTPUTS_DIR, sanitize_filename(prompt))

    cmd = [
        "tela", "render",
        "--models", MODELS_DIR,
        "--checkpoint", ckpt,
        "--steps", str(int(steps)),
        "--cfg", str(float(cfg)),
        "--width", str(int(width)),
        "--height", str(int(height)),
        "--frames", str(int(frames)),
        "--prompt", prompt.strip(),
        "-o", out_file,
    ]

    if ref_images:
        for item in ref_images:
            img_path = item[0] if isinstance(item, (list, tuple)) else item
            if img_path and os.path.exists(img_path):
                cmd.extend(["--ref", img_path])

    if extra_flags and extra_flags.strip():
        cmd.extend(extra_flags.strip().split())

    yield None, None, "0% — Iniciando render..."

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except Exception as exc:
        yield None, None, f"No se pudo lanzar tela render: {exc}"
        return

    log_lines: list[str] = []
    last_pct = -1
    last_emit = time.time()
    start_time = time.time()

    for line in iter(proc.stdout.readline, ""):
        log_lines.append(line)

        # Detectar "step N/M" o "N/M" en cualquier parte de la línea
        m = re.search(r"(?:step\s*)?(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
        if m:
            done, total = int(m.group(1)), int(m.group(2))
            if total > 0 and 0 <= done <= total:
                pct = int(done / total * 100)
                # Solo emitimos si cambia al menos 10% (o si llega a 100)
                if pct >= last_pct + 10 or pct == 100:
                    last_pct = pct
                    last_emit = time.time()
                    short = line.strip()[-70:]
                    yield None, None, f"{pct}% — {short}"
                    continue

        # Si no hay cambio de %, mantenemos la UI viva cada 5s
        now = time.time()
        if now - last_emit >= 5:
            last_emit = now
            elapsed = int(now - start_time)
            short = line.strip()[-70:]
            yield None, None, f"{max(last_pct, 0)}% ({elapsed}s) — {short}"

    proc.stdout.close()
    proc.wait()
    log_out = "".join(log_lines)

    if proc.returncode != 0 or not os.path.exists(out_file):
        yield None, None, f"Error (código {proc.returncode}):\n{log_out[-3500:]}"
        return

    yield out_file, out_file, f"100% ✅ Listo: {out_file}\n{log_out[-2000:]}"


with gr.Blocks(title="Tela Video Runner") as demo:
    gr.Markdown("### Tela Render — Perfil rápido estable")
    with gr.Row():
        with gr.Column():
            prompt_in = gr.Textbox(label="Prompt", lines=3, placeholder="Describe la escena...")
            refs_in = gr.File(
                label="Imágenes de referencia (opcional, una o varias)",
                file_count="multiple",
                type="filepath",
            )
            with gr.Row():
                width_in = gr.Number(label="Ancho", value=832, precision=0)
                height_in = gr.Number(label="Alto", value=480, precision=0)
                frames_in = gr.Number(label="Cuadros", value=25, precision=0)
            with gr.Row():
                steps_in = gr.Slider(label="Pasos", minimum=1, maximum=30, step=1, value=5)
                cfg_in = gr.Number(label="CFG", value=1.0)
            ckpt_in = gr.Textbox(label="Checkpoint", value=DEFAULT_CKPT)
            flags_in = gr.Textbox(label="Extra flags", value=DEFAULT_FLAGS)
            run_btn = gr.Button("Generar Video", variant="primary")

        with gr.Column():
            video_out = gr.Video(label="Vista previa")
            file_out = gr.File(label="Descargar MP4")
            status_out = gr.Textbox(label="Estado / Log", lines=12)

    run_btn.click(
        fn=render_video,
        inputs=[
            prompt_in,
            refs_in,
            width_in,
            height_in,
            frames_in,
            steps_in,
            cfg_in,
            flags_in,
            ckpt_in,
        ],
        outputs=[video_out, file_out, status_out],
    )

if __name__ == "__main__":
    # ⚠️ .queue() es OBLIGATORIO para que yield() streamee en tiempo real
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
