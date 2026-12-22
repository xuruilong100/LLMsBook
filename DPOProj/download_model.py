import os
from pathlib import Path

from huggingface_hub import snapshot_download

MODELS = {
    "TinyLlama-1.1B-Chat-v0.6": "TinyLlama/TinyLlama-1.1B-Chat-v0.6",
}

MODEL_ROOT = Path(__file__).resolve().parent / "model"


def main():
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.net")

    for folder_name, model_id in MODELS.items():
        model_dir = MODEL_ROOT / folder_name
        print(f"正在下载模型 {model_id} 到 {model_dir}")
        snapshot_download(
            repo_id=model_id,
            local_dir=model_dir,
            endpoint=endpoint,
        )

    print("所有模型下载完成。")


if __name__ == "__main__":
    main()
