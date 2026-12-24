import argparse
import json

import torch
from baichuan.tokenization_baichuan import BaichuanTokenizer
from utils import load_chat_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="0", help="CUDA 设备编号，或 cpu")
    parser.add_argument("--model_path", type=str, default="output_dir_qlora/epoch-3-step-906-merge/", help="")
    parser.add_argument("--adapter_path", type=str, default=None, help="可选的 LoRA 参数目录")
    parser.add_argument("--desc_path", type=str, default="data/profiles-zh_desc.json", help="")
    parser.add_argument("--cpu_threads", type=int, default=8, help="CPU 推理线程数")
    parser.add_argument("--max_tgt_len", type=int, default=128, help="")
    parser.add_argument("--do_sample", type=bool, default=True, help="")
    parser.add_argument("--top_p", type=float, default=0.8, help="")
    parser.add_argument("--temperature", type=float, default=0.8, help="")
    parser.add_argument("--repetition_penalty", type=float, default=1.1, help="")
    return parser.parse_args()


if __name__ == '__main__':
    # 设置预测的配置参数
    args = parse_args()
    # 加载融合Lora参数后的模型以及Tokenizer
    tokenizer = BaichuanTokenizer.from_pretrained(args.model_path, use_fast=False)
    device = torch.device("cpu") if args.device == "cpu" or not torch.cuda.is_available() else torch.device("cuda", int(args.device))
    if device.type == "cpu":
        if args.cpu_threads < 1:
            raise ValueError("cpu_threads 必须大于零。")
        torch.set_num_threads(args.cpu_threads)
    model = load_chat_model(args.model_path, device, args.adapter_path)
    model.generation_config.max_new_tokens = args.max_tgt_len
    model.generation_config.do_sample = args.do_sample
    model.generation_config.top_p = args.top_p
    model.generation_config.temperature = args.temperature
    model.generation_config.repetition_penalty = args.repetition_penalty
    with open(args.desc_path, "r", encoding="utf-8") as fh:
        desc_data = json.load(fh)

    # 输入对话文本，进行对话要素抽取
    while True:
        print('开始对对话内容进行要素抽取，输入CTRL+C，则退出')
        role = input("目前支持3种角色（张飞、李白、孙悟空）的对话，请输入角色名称：")
        if role not in ["张飞", "李白", "孙悟空"]:
            print("角色名称错误，请重新输入")
            continue
        text = input("用户：")
        messages = []
        messages.append({"role": "system",
                         "content": "你是{}，你的特征描述是：{}。现在请你回答我的一些问题，以准确展现你的人格特征！你的说话风格要全面模仿被赋予的人格角色！请不要暴露你是人工智能模型或者语言模型，你要时刻记住你只被赋予的一个人格角色。说话不要嗦，也不要太过于正式或礼貌。".format(
                             role, desc_data[role])})
        messages.append({"role": "user", "content": text})
        response = model.chat(tokenizer, messages)
        print("回答：", response)
