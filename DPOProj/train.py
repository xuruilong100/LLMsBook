import argparse
import os
from pathlib import Path

import torch
from peft import LoraConfig, TaskType
from trl import DPOTrainer, DPOConfig

from data_set import load_dataset
from download_model import MODEL_ROOT
from my_model import load_model

MODEL_DIR = MODEL_ROOT / "TinyLlama-1.1B-Chat-v0.6"


def train(train_data, dev_data, model, tokenizer, ref_model):
    """
    训练模型
    Args:
        train_data: 训练数据集
        dev_data： 验证数据集
        model: 模型
        tokenizer: 分词器
        ref_model: 参考模型
    Returns:
    """
    training_args = DPOConfig(
        per_device_train_batch_size=1,  # CPU训练降低单步内存占用
        per_device_eval_batch_size=1,  # CPU验证降低内存占用
        max_steps=200,  # 最大步数
        logging_steps=10,  # 日志打印步数
        save_steps=50,  # 降低CPU训练期间频繁保存的开销
        gradient_accumulation_steps=16,  # 保持有效batch size为16
        activation_checkpointing=True,  # 梯度检查点机制
        learning_rate=5e-4,  # 学习率
        eval_strategy="steps",  # 验证策略
        eval_steps=50,  # 验证集经过多少步验证一次
        max_length=512,  # 最大序列长度
        beta=0.1,  # 参考模型的温度参数
        output_dir="result-dpo",  # 输出路径
        report_to="tensorboard",  # 报告显示在tensorboard
        lr_scheduler_type="cosine",  # 学习率调度器类型
        warmup_steps=20,  # 热身步数
        optim="adamw_torch",  # 优化器算法
        dataloader_num_workers=0,  # Windows CPU训练避免额外数据加载进程开销
        dataloader_pin_memory=False,  # CPU训练无需锁页内存
        remove_unused_columns=False,  # 是否剔除数据集中不相关列
        bf16=False,  # 是否开启BF16
        fp16=False,  # CPU训练使用FP32
        use_cpu=True,  # 使用CPU训练
        run_name=f"dpo",  # 运行名称
    )
    # 设置peft

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,  # lora任务类型
        inference_mode=False,  # 是否开启推理模型
        r=8,  # 秩
        lora_alpha=16,  # 归一化超参数
        lora_dropout=0.05,  # 超参数
    )
    trainer = DPOTrainer(
        model,  # 模型
        ref_model=ref_model,  # 参考模型
        args=training_args,  # 训练参数
        train_dataset=train_data,  # 训练数据
        eval_dataset=dev_data,  # 验证数据
        processing_class=tokenizer,  # 分词器
        peft_config=peft_config,  # peft配置参数
    )
    train_result = trainer.train()
    trainer.save_model("result")


def main():
    parser = argparse.ArgumentParser(description="在 CPU 上训练 DPO 模型")
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="PyTorch 算子内 CPU 线程数（默认最多 8 个）",
    )
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads 必须大于 0")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    print(
        f"PyTorch CPU 线程数: {torch.get_num_threads()}，算子间线程数: {torch.get_num_interop_threads()}"
    )

    model, tokenizer, ref_model = load_model(str(MODEL_DIR))
    data_path = (
        Path(__file__).resolve().parent / "data" / "zhihu_rlhf_3k" / "zhihu_3k_rlfh.tsv"
    )
    train_data, dev_data = load_dataset(data_path)
    train(train_data, dev_data, model, tokenizer, ref_model)


if __name__ == "__main__":
    main()
