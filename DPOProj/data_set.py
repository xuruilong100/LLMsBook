from pathlib import Path

from datasets import load_dataset as load_hf_dataset


def load_dataset(dataset_name, ratio=0.1):
    """
    加载偏好对齐数据集
    数据集链接：https://huggingface.co/datasets/liyucheng/zhihu_rlhf_3k
    Args:
        dataset_name: 本地TSV文件路径或Hugging Face数据集名称
        ratio: 验证集占总数据集比例

    Returns:
        train_data: 偏好对齐训练样本
        dev_data: 偏好对齐验证样本
    """
    if Path(dataset_name).suffix.lower() == ".tsv":
        data_zh = load_hf_dataset("csv", data_files=str(dataset_name), delimiter="\t")
    else:
        data_zh = load_hf_dataset(path=dataset_name)
    data_all = data_zh["train"].train_test_split(ratio)
    train_data = data_all["train"]
    dev_data = data_all["test"]
    print(len(train_data))
    print(len(dev_data))
    return train_data, dev_data
