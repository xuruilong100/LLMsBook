import os

from huggingface_hub import snapshot_download

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

snapshot_download(
    repo_id="Tongjilibo/MiniLLM-0.2B-Base",
    local_dir="./MiniLLM-0.2B-Base",
    local_dir_use_symlinks=False,
    resume_download=True,
)
