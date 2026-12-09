"""Deploy the Streamlit speech-to-text app on Modal."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = "/root/sa-asr"
PORT = 8000
MODEL_ID = "KekeCode/sa-asr-whisper-lora-v6"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .run_commands("mkdir -p /root/sa-asr")
    .add_local_file(ROOT / "pyproject.toml", f"{REMOTE_ROOT}/pyproject.toml", copy=True)
    .add_local_dir(ROOT / "src", f"{REMOTE_ROOT}/src", copy=True)
    .add_local_dir(ROOT / "app", f"{REMOTE_ROOT}/app", copy=True)
    .add_local_dir(ROOT / "configs", f"{REMOTE_ROOT}/configs", copy=True)
    .add_local_file(ROOT / "models" / "text_lid.json.gz", f"{REMOTE_ROOT}/models/text_lid.json.gz", copy=True)
    .run_commands(f"python -m pip install --no-cache-dir -e '{REMOTE_ROOT}[app]'")
)

app = modal.App("sa-asr-streamlit")
hf_secret = modal.Secret.from_name("sa-asr-hf")
hf_cache = modal.Volume.from_name("sa-asr-hf-cache", create_if_missing=True, version=2)
feedback = modal.Volume.from_name("sa-asr-feedback", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="L4",
    secrets=[hf_secret],
    volumes={
        "/root/.cache/huggingface": hf_cache,
        f"{REMOTE_ROOT}/data/feedback": feedback,
    },
    scaledown_window=300,
)
@modal.concurrent(max_inputs=100)
@modal.web_server(PORT, startup_timeout=300)
def streamlit():
    env = os.environ.copy()
    env["HF_HOME"] = "/root/.cache/huggingface"
    env.setdefault("SA_ASR_MODEL", MODEL_ID)
    subprocess.Popen(
        [
            "streamlit",
            "run",
            f"{REMOTE_ROOT}/app/streamlit_app.py",
            f"--server.port={PORT}",
            "--server.address=0.0.0.0",
            "--server.enableCORS=false",
            "--server.enableXsrfProtection=false",
        ],
        cwd=REMOTE_ROOT,
        env=env,
    )
