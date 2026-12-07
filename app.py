import os
import subprocess
import time
import gradio as gr

os.makedirs("/workspace/outputs", exist_ok=True)

def get_tela_help():
    try:
        res = subprocess.run(["tela", "--help"], capture_output=True, text=True)
        return res.stdout or res.stderr
    except Exception as e:
        return f"Error leyendo ayuda de tela: {e}"

def generate_video(prompt, ref_image, steps, width, height, extra_flags):
    if not prompt.strip():
        return None, "Escribe un prompt primero."

    out_path = f"/workspace/outputs/tela_{int(time.time())}.mp4"
    cmd = [
        "tela",
        "--prompt", prompt,
        "--steps", str(int(steps)),
        "--width", str(int(width)),
        "--height", str(int(height)),
        "--output", out_path,
    ]
    if ref_image:
        cmd.extend(["--image", ref_image])
    if extra_flags.strip():
        cmd.extend(extra_flags.strip().split())

    proc = subprocess.run(cmd, capture_output=True, text=True)
    logs = f"$ {' '.join(cmd)}\n\n{proc.stdout}\n{proc.stderr}"

    if proc.returncode == 0 and os.path.exists(out_path):
        return out_path, logs
    return None, logs

with gr.Blocks(title="Tela Web UI") as demo:
    gr.Markdown("## Tela — Generación MiniMax-H3 en Web")
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="Prompt", lines=4, placeholder="Describe la escena...")
            ref_image = gr.Image(label="Imagen de referencia (opcional)", type="filepath")
            with gr.Row():
                steps = gr.Number(label="Pasos", value=8, precision=0)
                width = gr.Number(label="Ancho", value=832, precision=0)
                height = gr.Number(label="Alto", value=480, precision=0)
            extra_flags = gr.Textbox(
                label="Flags adicionales de tela (ej: --ref-tokens codec --quant int4)",
                value=""
            )
            btn = gr.Button("Generar Video", variant="primary")
        with gr.Column():
            video_out = gr.Video(label="Resultado (.mp4)")
            logs_out = gr.Textbox(label="Salida de consola", lines=12)

    with gr.Accordion("Ver flags disponibles de tela (--help)", open=False):
        gr.Code(value=get_tela_help(), language="shell")

    btn.click(
        fn=generate_video,
        inputs=[prompt, ref_image, steps, width, height, extra_flags],
        outputs=[video_out, logs_out]
    )

demo.launch(share=True)
