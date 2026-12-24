import argparse
import math
import os

# import deepspeed
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm
from transformers import GenerationConfig, get_linear_schedule_with_warmup

from baichuan.tokenization_baichuan import BaichuanTokenizer
from utils import Baichuan2PromptDataSet
from utils import print_trainable_parameters, print_rank_0, to_device, set_random_seed, save_model, DataCollator, \
    find_all_linear_names, evaluation, load_quantized_model

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    from tensorboard import SummaryWriter


def parse_args():
    parser = argparse.ArgumentParser()
    # 模型配置
    parser.add_argument("--model_name_or_path", type=str, help="", required=True)
    # 数据配置
    parser.add_argument("--train_path", default="", type=str, help="")
    parser.add_argument("--test_path", default="", type=str, help="")
    parser.add_argument("--max_len", type=int, default=256, help="")
    parser.add_argument("--max_src_len", type=int, default=128, help="")
    parser.add_argument("--is_skip", action='store_true', help="")
    # 训练配置
    parser.add_argument("--per_device_train_batch_size", type=int, default=1, help="")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="")
    parser.add_argument("--num_train_epochs", type=int, default=1, help="")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="")
    parser.add_argument("--warmup_ratio", type=float, default=0.1, help="")
    parser.add_argument("--output_dir", type=str, default=None, help="")
    parser.add_argument("--seed", type=int, default=1234, help="")
    parser.add_argument("--show_loss_step", default=10, type=int, help="")
    parser.add_argument("--gradient_checkpointing", action='store_true', help="")
    parser.add_argument("--cpu_threads", type=int, default=8, help="CPU 训练线程数")
    parser.add_argument("--save_model_step", default=None, type=int, help="")
    # QLoRA配置
    parser.add_argument("--lora_dim", type=int, default=8, help="")
    parser.add_argument("--lora_alpha", type=int, default=30, help="")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="")

    return parser.parse_args()


def train():
    # 设置模型训练参数
    args = parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("此训练脚本仅支持单设备，请不要使用多进程启动。")
    if args.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps 必须大于零。")
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cpu":
        if args.cpu_threads < 1:
            raise ValueError("cpu_threads 必须大于零。")
        torch.set_num_threads(args.cpu_threads)
    args.global_rank = 0
    # 设置tensorboard，记录训练过程中的loss以及ppl
    if args.global_rank <= 0:
        tb_write = SummaryWriter()
    # 设置随机种子，方便模型复现
    set_random_seed(args.seed)
    # 加载百川模型分词器
    tokenizer = BaichuanTokenizer.from_pretrained(args.model_name_or_path)
    # 加载百川模型
    model = load_quantized_model(args.model_name_or_path, device)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if getattr(model, "generation_config", None) is None:
        model.generation_config = GenerationConfig.from_pretrained(args.model_name_or_path)
    # 找到模型中所有的全连接层
    lora_module_name = find_all_linear_names(model)
    # 设置Lora配置，并生成外挂可训练参数
    config = LoraConfig(r=args.lora_dim,
                        lora_alpha=args.lora_alpha,
                        target_modules=lora_module_name,
                        lora_dropout=args.lora_dropout,
                        bias="none",
                        task_type="CAUSAL_LM",
                        inference_mode=False,
                        )
    model = get_peft_model(model, config)
    model.config.torch_dtype = torch.float32
    # 打印可训练参数
    for name, param in model.named_parameters():
        if param.requires_grad == True:
            print_rank_0(name, 0)
    print_trainable_parameters(model)
    print(model.generation_config)

    # 加载模型训练所需要的数据
    train_dataset = Baichuan2PromptDataSet(args.train_path, tokenizer, args.max_len, args.max_src_len,
                                           model.generation_config, args.is_skip)
    test_dataset = Baichuan2PromptDataSet(args.test_path, tokenizer, args.max_len, args.max_src_len,
                                          model.generation_config, args.is_skip)
    if not train_dataset:
        raise ValueError("训练集为空；请检查数据或关闭 --is_skip。")
    if not test_dataset:
        raise ValueError("测试集为空；请检查数据或关闭 --is_skip。")
    train_sampler = RandomSampler(train_dataset)
    test_sampler = SequentialSampler(test_dataset)

    data_collator = DataCollator(tokenizer)
    train_dataloader = DataLoader(train_dataset, collate_fn=data_collator, sampler=train_sampler,
                                  batch_size=args.per_device_train_batch_size)
    test_dataloader = DataLoader(test_dataset, collate_fn=data_collator, sampler=test_sampler,
                                 batch_size=args.per_device_train_batch_size)
    print_rank_0("len(train_dataloader) = {}".format(len(train_dataloader)), args.global_rank)
    print_rank_0("len(train_dataset) = {}".format(len(train_dataset)), args.global_rank)

    num_training_steps = args.num_train_epochs * math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    print_rank_0("num_training_steps = {}".format(num_training_steps), args.global_rank)
    num_warmup_steps = int(args.warmup_ratio * num_training_steps)
    print_rank_0("num_warmup_steps = {}".format(num_warmup_steps), args.global_rank)

    # 设置模型gradient_checkpointing
    if args.gradient_checkpointing or device.type == "cpu":
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.learning_rate, betas=(0.9, 0.95), eps=1e-8, weight_decay=args.weight_decay,
    )
    lr_scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    optimizer.zero_grad()
    tr_loss, logging_loss = 0.0, 0.0
    logged_batches = 0
    global_step = 0
    # 模型开始训练
    for epoch in range(args.num_train_epochs):
        print_rank_0("Beginning of Epoch {}/{}, Total Micro Batches {}".format(epoch + 1, args.num_train_epochs,
                                                                               len(train_dataloader)), args.global_rank)
        model.train()
        # 遍历所有数据
        for step, batch in tqdm(enumerate(train_dataloader), total=len(train_dataloader), unit="batch"):
            batch = to_device(batch, device)
            # 获取训练结果
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                outputs = model(**batch, use_cache=False)
                loss = outputs.loss
            # 损失进行回传
            group_start = (step // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
            group_size = min(args.gradient_accumulation_steps, len(train_dataloader) - group_start)
            (loss / group_size).backward()
            tr_loss += loss.item()
            logged_batches += 1
            if (step + 1) % args.gradient_accumulation_steps == 0 or step + 1 == len(train_dataloader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                # 损失值记录
                if global_step % args.show_loss_step == 0:
                    if args.global_rank <= 0:
                        tb_write.add_scalar("train_loss", (tr_loss - logging_loss) / logged_batches, global_step)
                        logging_loss = tr_loss
                        logged_batches = 0
                # 模型保存并验证测试集的PPL值
                if args.save_model_step is not None and global_step % args.save_model_step == 0:
                    ppl = evaluation(model, test_dataloader, device)
                    if args.global_rank <= 0:
                        tb_write.add_scalar("ppl", ppl, global_step)
                        print_rank_0("save_model_step-{}: ppl-{}".format(global_step, ppl), args.global_rank)
                    if args.global_rank <= 0:
                        save_model(model, tokenizer, args.output_dir, f"epoch-{epoch + 1}-step-{global_step}")
                    model.train()
        # 每个Epoch对模型进行一次测试，记录测试集的损失
        ppl = evaluation(model, test_dataloader, device)
        if args.global_rank <= 0:
            tb_write.add_scalar("ppl", ppl, global_step)
            print_rank_0("save_model_step-{}: ppl-{}".format(global_step, ppl), args.global_rank)
        if args.global_rank <= 0:
            save_model(model, tokenizer, args.output_dir, f"epoch-{epoch + 1}-step-{global_step}")


if __name__ == "__main__":
    train()
