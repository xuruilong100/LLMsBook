import argparse
import os

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_result(model_path, question, max_new_tokens=256):
    """
    :param model_path:  模型路径
    :param question: 问题
    :return:
    """
    if os.path.isfile(os.path.join(model_path, "adapter_config.json")):
        peft_config = PeftConfig.from_pretrained(model_path)
        base_model_path = peft_config.base_model_name_or_path
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path, trust_remote_code=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path, trust_remote_code=True
        )
        model = PeftModel.from_pretrained(model, model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    input_ids = tokenizer.encode(question, add_special_tokens=False)
    input_ids = tokenizer.build_inputs_with_special_tokens(input_ids)
    input_ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    response = tokenizer.decode(
        output_ids[0, input_ids.shape[1] :], skip_special_tokens=True
    )
    print(response)


def parse_args():
    parser = argparse.ArgumentParser(description="MiniLLM inference test.")
    parser.add_argument(
        "--model_path", type=str, required=True, help="待测试的模型保存路径"
    )
    parser.add_argument(
        "--instruction_text",
        type=str,
        default="",
        help="测试输入的指令",
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=256, help="最多生成的token数"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    question = args.instruction_text + "写一个制作披萨的步骤指南。"
    get_result(
        model_path=args.model_path,
        question=question,
        max_new_tokens=args.max_new_tokens,
    )
