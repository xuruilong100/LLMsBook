import os
from pathlib import Path

from huggingface_hub import snapshot_download

DATAS = {
    "train_0.5M_CN": "BelleGroup/train_0.5M_CN",
}

DATA_ROOT = Path(__file__).resolve().parent / "data"


def main():
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.net")

    for folder_name, data_id in DATAS.items():
        data_dir = DATA_ROOT / folder_name
        print(f"正在下载数据 {data_id} 到 {data_dir}")
        snapshot_download(
            repo_id=data_id,
            repo_type="dataset",
            local_dir=data_dir,
            endpoint=endpoint,
        )

    print("所有数据下载完成。")


if __name__ == "__main__":
    main()
