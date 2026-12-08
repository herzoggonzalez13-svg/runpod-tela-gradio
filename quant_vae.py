import glob
import os
import sys
import numpy as np
from safetensors.numpy import load_file, save_file

OUT_PATH = "/workspace/tela_models/vae/minimax_h3_video_vae_int8_convrot.safetensors"
TMP_PATH = OUT_PATH + ".tmp"


def find_source_vae() -> str | None:
    candidates = [
        "/workspace/tela_models/vae/minimax_h3_video_vae_fp16.safetensors",
        "/workspace/tela_models/vae/minimax_h3_video_vae.safetensors",
        "/workspace/tela_models/vae/vae.safetensors",
    ]
    for p in candidates:
        if os.path.isfile(p) and not os.path.islink(p):
            return p

    patterns = [
        "/workspace/tela_models/**/*vae*.safetensors",
        "/root/.cache/**/*vae*.safetensors",
        "/opt/**/*vae*.safetensors",
    ]
    for pat in patterns:
        for match in glob.glob(pat, recursive=True):
            base = os.path.basename(match).lower()
            if "int8" not in base and os.path.isfile(match) and not os.path.islink(match):
                return match
    return None


def quantize_tensor_int8(arr: np.ndarray):
    arr_f32 = arr.astype(np.float32, copy=False)
    max_abs = np.max(np.abs(arr_f32), axis=tuple(range(1, arr_f32.ndim)), keepdims=True)
    scale = np.maximum(max_abs / 127.0, 1e-8).astype(np.float32)
    q = np.clip(np.round(arr_f32 / scale), -127, 127).astype(np.int8)
    return q, np.squeeze(scale).astype(np.float32)


def main() -> int:
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    if os.path.isfile(OUT_PATH) and not os.path.islink(OUT_PATH) and os.path.getsize(OUT_PATH) > 1_000_000_000:
        print(f"[quant_vae] Ya existe VAE INT8 válido en {OUT_PATH}, omitiendo.")
        return 0

    src_path = find_source_vae()
    if not src_path:
        print("[quant_vae] Aviso: no se encontró VAE base FP16/BF16 para cuantizar.")
        return 0

    print(f"[quant_vae] Cargando VAE origen: {src_path}")
    tensors = load_file(src_path)
    out_tensors: dict[str, np.ndarray] = {}

    for key, tensor in tensors.items():
        if np.issubdtype(tensor.dtype, np.floating) and tensor.ndim >= 2:
            q_arr, scale_arr = quantize_tensor_int8(tensor)
            out_tensors[key] = q_arr
            out_tensors[f"{key}.scale"] = scale_arr
        else:
            out_tensors[key] = tensor

    if os.path.exists(TMP_PATH):
        os.remove(TMP_PATH)

    save_file(out_tensors, TMP_PATH)
    os.replace(TMP_PATH, OUT_PATH)
    print(f"[quant_vae] Generado correctamente: {OUT_PATH} ({os.path.getsize(OUT_PATH) / (1024**3):.2f} GB)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        if os.path.exists(TMP_PATH):
            try:
                os.remove(TMP_PATH)
            except OSError:
                pass
        print(f"[quant_vae] Error durante la cuantización: {exc}", file=sys.stderr)
        sys.exit(1)
