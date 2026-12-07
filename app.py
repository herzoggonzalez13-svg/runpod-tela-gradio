import os
import subprocess
import time
import gradio as gr

os.makedirs("/workspace/outputs", exist_ok=True)
os.makedirs("/workspace/tela_models", exist_ok=True)

def run_diag():
    res = subprocess.run(["tela", "doctor"], capture_output=True, text=True)
    help_res = subprocess.run(["tela", "--help"], capture_output=True, text=True)
    return f"=== TELA DOCTOR ===\n{res.stdout}\n{res.stderr}\n\n=== TELA HELP ===\n{help_res.stdout}"

def generate_video(prompt, ref_images, preset, steps, width, height, frames, ref_tokens, extra_flags):
    if not prompt.strip():
        return None, "Escribe un prompt primero."

    out_path = f"/workspace/outputs/tela_{int(time.time())}.mp4"
    cmd = [
        "tela", "render",
        "--prompt", prompt,
        "--steps", str(int(steps)),
        "--width", str(int(width)),
        "--height", str(int(height)),
        "--frames", str(int(frames)),
        "--ref-tokens", ref_tokens,
        "-o", out_path,
    ]
    if preset and preset != "ninguno":
        cmd.extend(["--preset", preset])

    # Agrega cada imagen subida en la galería como un argumento --ref independiente
    if ref_images:
        for item in ref_images:
            img_path = item[0] if isinstance(item, (list, tuple)) else item
            if img_path:
                cmd.extend(["--ref", img_path])

    if extra_flags.strip():
        cmd.extend(extra_flags.strip().split())

    proc = subprocess.run(cmd, capture_output=True, text=True)
    logs = f"$ {' '.join(cmd)}\n\n{proc.stdout}\n{proc.stderr}"

    if proc.returncode == 0 and os.path.exists(out_path):
        return out_path, logs
    return None, logs

with gr.Blocks(title="Tela Web UI") as demo:
    gr.Markdown("## Tela — MiniMax-H3 / CodecOPSD en Web (Multi-Referencia)")
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", lines=4, placeholder="Describe la escena...")
            ref_images = gr.Gallery(
                label="Imágenes de referencia (--ref, puedes subir varias a la vez)",
                type="filepath",
                columns=3,
                height="auto"
            )
            with gr.Row():
                preset = gr.Dropdown(
                    label="Preset oficial",
                    choices=["ninguno", "default", "anyflow2-t2va", "anyflow2-ref2va", "viggle-remake"],
                    value="default"
                )
                ref_tokens = gr.Dropdown(
                    label="Poda de tokens (--ref-tokens)",
                    choices=["auto", "codec", "full", "drop"],
                    value="codec"
                )
            with gr.Row():
                steps = gr.Number(label="Pasos", value=8, precision=0)
                frames = gr.Number(label="Frames", value=121, precision=0)
                width = gr.Number(label="Ancho", value=832, precision=0)
                height = gr.Number(label="Alto", value=480, precision=0)
            extra_flags = gr.Textbox(
                label="Flags extra (ej: --vram-budget 20gb --audio generate)",
                value=""
            )
            btn = gr.Button("Generar Video", variant="primary")
        with gr.Column():
            video_out = gr.Video(label="Resultado (.mp4)")
            logs_out = gr.Textbox(label="Salida de consola", lines=14)

    with gr.Accordion("Diagnóstico del sistema (tela doctor) y ayuda completa", open=False):
        gr.Code(value=run_diag(), language="shell")

    btn.click(
        fn=generate_video,
        inputs=[prompt, ref_images, preset, steps, width, height, frames, ref_tokens, extra_flags],
        outputs=[video_out, logs_out]
    )

demo.launch(share=True)
