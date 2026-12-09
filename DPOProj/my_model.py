import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_path):
    """
    加载模型
    模型链接：https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v0.6
    Args:
        model_path: 模型路径【注意务必是HF支持的路径格式格式】

    Returns:
        model: 加载好的模型
        tokenizer: 与之相对应的分词器
        ref_model: None；DPOTrainer通过禁用LoRA适配器使用基础模型作为参考模型
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    # DPOTrainer通过禁用LoRA适配器使用基础模型作为参考模型，无需重复加载模型。
    return model, tokenizer, None
