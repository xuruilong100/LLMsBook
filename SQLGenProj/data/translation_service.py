import os
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class Translation:
    def __init__(self, model_path=None, cpu_threads=None) -> None:
        if not model_path:
            model_path = str(
                Path(__file__).resolve().parent.parent / "model" / "opus-mt-zh-en"
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            if cpu_threads is None:
                cpu_threads = min(8, os.cpu_count() or 1)
            if cpu_threads < 1:
                raise ValueError("cpu_threads must be a positive integer")
            torch.set_num_threads(cpu_threads)
        self.tokenizer_ez = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )
        self.model_ez = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            local_files_only=True,
        ).to(self.device)
        self.model_ez.eval()
        print("Model init finished")

    def translate(self, text):
        if not text:
            return ""

        batch = self.tokenizer_ez(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        batch = {name: tensor.to(self.device) for name, tensor in batch.items()}

        with torch.inference_mode():
            translation = self.model_ez.generate(**batch)

        result = self.tokenizer_ez.batch_decode(
            translation,
            skip_special_tokens=True,
        )
        return result[0].strip()
