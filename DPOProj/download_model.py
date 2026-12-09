import hashlib
import os
from pathlib import Path
from urllib.request import Request, urlopen

from huggingface_hub import HfApi, snapshot_download


MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v0.6"
MODEL_DIR = Path(__file__).resolve().parent / "model" / "TinyLlama-1.1B-Chat-v0.6-pytorch"


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_weights(endpoint, revision, size, sha256):
    target = MODEL_DIR / "model.safetensors"
    partial = MODEL_DIR / "model.safetensors.incomplete"
    if target.exists():
        if target.stat().st_size != size or file_sha256(target) != sha256:
            raise ValueError(f"现有权重文件校验失败，请检查或移走该文件: {target}")
        return

    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"未完成的权重文件大于预期，请检查或移走该文件: {partial}")
    if offset < size:
        url = f"{endpoint.rstrip('/')}/{MODEL_ID}/resolve/{revision}/model.safetensors"
        request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        with urlopen(request, timeout=60) as response:
            if offset and response.status == 206:
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-"):
                    raise ValueError(f"服务器返回了不匹配的 Content-Range: {content_range}")
                mode = "ab"
            elif response.status == 200:
                mode = "wb"
            else:
                raise ValueError(f"权重下载返回了意外的 HTTP 状态: {response.status}")
            with partial.open(mode) as file:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    file.write(chunk)

    if partial.stat().st_size != size or file_sha256(partial) != sha256:
        raise ValueError(f"下载的权重文件校验失败，请检查或移走该文件后重试: {partial}")
    partial.replace(target)


def main():
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.net")
    info = HfApi(endpoint=endpoint).model_info(MODEL_ID, files_metadata=True)
    weights = next(file for file in info.siblings if file.rfilename == "model.safetensors")
    if not info.sha or not weights.lfs or weights.size is None:
        raise ValueError("模型仓库缺少权重文件的版本或校验信息")

    model_dir = snapshot_download(
        repo_id=MODEL_ID,
        revision=info.sha,
        local_dir=MODEL_DIR,
        endpoint=endpoint,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer.model",
            "tokenizer_config.json",
        ],
    )
    print("正在下载并校验 PyTorch 权重，文件约 2.2 GB。")
    download_weights(endpoint, info.sha, weights.size, weights.lfs.sha256)
    print(f"模型已下载至: {model_dir}")


if __name__ == "__main__":
    main()
