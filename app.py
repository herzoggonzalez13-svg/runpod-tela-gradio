import os
import subprocess
import time
import glob
import gradio as gr

TELA_MODELS = os.environ.get("TELA_MODELS", "/workspace/tela_models")
TELA_OUTPUT_DIR = os.environ.get("TELA_OUTPUT_DIR", "/workspace/outputs")
os.makedirs(TELA_OUTPUT_DIR, exist_ok=True)


def run_diag():
    try:
        doc = subprocess.run(["tela", "doctor"], capture_output=True, text=True)
        hlp = subprocess.run(["tela", "--help"], capture_output=True, text=True)
        return f"--- TELA DOCTOR ---\n{doc.stdout}{doc.stderr}\n\n--- TELA HELP ---\n{hlp.stdout}{hlp.stderr}"
    except Exception as e:
        return f"Error ejecutando tela: {e}"


def generate_video(
    prompt,
    ref1,
    ref2,
    ref3,
    ref4,
    width,
    height,
    frames,
    steps,
    cfg,
    seed,
    ref_tokens,
    extra_flags,
):
    if not prompt or not prompt.strip():
        return None, "Error: Escribe un prompt antes de generar."

    ts = int(time.time())
    out_path = os.path.join(TELA_OUTPUT_DIR, f"tela_{ts}.mp4")

    cmd = [
        "tela",
        "render",
        "--prompt",
        prompt.strip(),
        "--checkpoint",
        "minimax-h3-ref2va-int4.safetensors",
        "--width",
        str(int(width)),
        "--height",
        str(int(height)),
        "--frames",
        str(int(frames)),
        "--steps",
        str(int(steps)),
        "--cfg",
        str(float(cfg)),
        "--ref-tokens",
        ref_tokens,
        "--vae-int8",
        "off",
        "-o",
        out_path,
    ]

    if int(seed) >= 0:
        cmd.extend(["--seed", str(int(seed))])

    # Añadir múltiples imágenes de referencia en orden (<picture 1>, <picture 2>, etc.)
    for ref_img in [ref1, ref2, ref3, ref4]:
        if ref_img:
            cmd.extend(["--ref", ref_img])

    # Si se activa poda codec, cargar automáticamente el LoRA de CodecOPSD si existe
    if ref_tokens == "codec":
        lora_path = os.path.join(TELA_MODELS, "loras", "codecopsd_minimax_h3_ref2va.safetensors")
        if os.path.exists(lora_path):
            cmd.extend(["--lora", "codecopsd_minimax_h3_ref2va.safetensors:1.0:ref"])

    if extra_flags and extra_flags.strip():
        cmd.extend(extra_flags.strip().split())

    cmd_str = "$ " + " ".join(cmd)
    logs = [cmd_str, ""]

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    for line in proc.stdout:
        logs.append(line.rstrip())

    proc.wait()

    if proc.returncode == 0 and os.path.exists(out_path):
        return out_path, "\n".join(logs)

    # Buscar el último mp4 creado si tela autonombro la salida
    mp4s = sorted(glob.glob(os.path.join(TELA_OUTPUT_DIR, "*.mp4")), key=os.path.getmtime)
    if proc.returncode == 0 and mp4s:
        return mp4s[-1], "\n".join(logs)

    return None, "\n".join(logs)


with gr.Blocks(title="Tela Web UI - MiniMax-H3") as demo:
    gr.Markdown("## Tela Web UI — MiniMax-H3 INT4 (Multi-Referencia)")

    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Prompt (usa <picture 1>, <picture 2>, <picture 3>, <picture 4>)",
                lines=3,
                placeholder="Ej: <picture 1> caminando junto a <picture 2> en la playa al atardecer...",
            )

            with gr.Row():
                ref1 = gr.Image(label="Referencia 1 (<picture 1>)", type="filepath", height=160)
                ref2 = gr.Image(label="Referencia 2 (<picture 2>)", type="filepath", height=160)
            with gr.Row():
                ref3 = gr.Image(label="Referencia 3 (<picture 3>)", type="filepath", height=160)
                ref4 = gr.Image(label="Referencia 4 (<picture 4>)", type="filepath", height=160)

            with gr.Row():
                width = gr.Number(label="Ancho", value=832, precision=0)
                height = gr.Number(label="Alto", value=480, precision=0)
                frames = gr.Number(label="Frames (24 fps)", value=73, precision=0)

            with gr.Row():
                steps = gr.Slider(label="Steps", minimum=4, maximum=40, step=1, value=20)
                cfg = gr.Slider(label="CFG", minimum=1.0, maximum=10.0, step=0.5, value=3.5)
                seed = gr.Number(label="Seed (-1 = aleatorio)", value=-1, precision=0)

            with gr.Row():
                ref_tokens = gr.Dropdown(
                    label="Poda de tokens (--ref-tokens)",
                    choices=["full", "codec", "drop"],
                    value="full",
                )
                extra_flags = gr.Textbox(
                    label="Extra flags (opcional)",
                    placeholder="Ej: --sampler euler",
                )

            run_btn = gr.Button("Generar Video", variant="primary")

        with gr.Column(scale=1):
            video_out = gr.Video(label="Video Generado")
            console_out = gr.Textbox(label="Salida de consola", lines=18, interactive=False)

    with gr.Accordion("Diagnóstico del entorno (Tela Doctor & Help)", open=False):
        gr.Code(value=run_diag(), language="shell")

    run_btn.click(
        fn=generate_video,
        inputs=[prompt, ref1, ref2, ref3, ref4, width, height, frames, steps, cfg, seed, ref_tokens, extra_flags],
        outputs=[video_out, console_out],
    )

if __name__ == "__main__":
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )
