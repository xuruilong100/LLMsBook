本项目为书籍《大型语言模型实战指南：应用实践与场景落地》中第6章《大型语言模型的角色扮演应用》实战部分代码-基于Baichuan的角色扮演模型微调实战。

## 项目简介

利用Baichuan2-7B模型从角色扮演对话数据集中学习角色的身份、观点、经历、成就、社交关系、语言特征等知识内容，从而提高Baichuan2-7B模型在角色扮演场景的效果，同时让读者更加深度地了解大型语言模型在角色扮演场景中如何进行微调。

项目主要结构如下：

- data：存放数据的文件夹
    - rolebench-zh_role_specific_train.jsonl
    - rolebench-zh_general_train.jsonl
    - rolebench-zh_role_specific_test.jsonl
    - rolebench-zh_general_test.jsonl
- baichuan：Baichuan2-7B模型相关文件夹。
    - modeling_baichuan.py
    - tokenization_baichuan.py
    - configuration_baichuan.py
    - generation_utils.py
- data_helper.py：数据处理文件
- train.py：模型训练文件
- web_demo.py：模型推理web页面文件
- merge_params.py：模型参数合并文件
- utils.py：模型工具文件，包括模型数据类、参数打印函数、模型保存函数、模型验证函数、线性层查找函数等


## 数据处理

数据预处理需要运行data_helper.py文件，会在data文件夹中生成训练集和测试集文件。

命令如下：

```shell
python data_helper.py
```

注意：如果需要修改数据生成路径或名称，请修改data_helper.py文件78-83行，自行定义。

## 模型微调

模型训练需要运行train.py文件，会自动生成output_dir文件夹，存放每个save_model_step保存的模型文件。

Windows PowerShell 下，32 GB 内存和 CPU 版 PyTorch 的示例：

```powershell
.\.venv\Scripts\python.exe train.py `
    --model_name_or_path .\Baichuan2-7B-Chat `
    --train_path .\data\train.json `
    --test_path .\data\test.json `
    --output_dir .\output_dir `
    --learning_rate 1e-4 `
    --num_train_epochs 1 `
    --save_model_step 300
```

训练使用原生 PyTorch 单设备运行，不再需要 DeepSpeed，也不支持多卡。CPU 和 CUDA 都以 bitsandbytes NF4 量化线性层；CPU 使用 float32 计算，并自动启用梯度检查点。默认每批 1 条、梯度累积 4 次、序列长度 256、CPU 线程数 8，均可通过命令行调整。长样本会截断，至少为回复保留最多四分之一的序列空间；使用 `--is_skip` 则会跳过被截断的样本。学习率采用线性预热和线性衰减。

4 位量化减少模型内存，但加载、激活值和操作系统仍需额外内存，32 GB 不保证在所有数据或系统负载下都足够。CPU 训练 7B 模型可能非常慢；建议关闭其他占内存程序，必要时缩短 `--max_len`，并保留足够的系统虚拟内存。

Baichuan2-7B-Chat模型需要去 [HF](https://huggingface.co/baichuan-inc/Baichuan2-7B-Chat) 或 [HF-Mirror](https://hf-mirror.com/baichuan-inc/Baichuan2-7B-Chat) 下载

模型训练损失值变化示例如下：

![img.png](images/6_1.png)


## 模型推理
CPU 可以直接加载原始模型和训练保存的 LoRA 参数，无需先合并模型。将下面的适配器路径替换为实际保存的目录：

```powershell
.\.venv\Scripts\python.exe web_demo.py `
    --device cpu `
    --model_path .\Baichuan2-7B-Chat `
    --adapter_path .\output_dir\epoch-1-step-1002 `
    --desc_path .\data\profiles-zh_desc.json
```

命令行推理可使用相同参数调用 `predict.py`。CPU 推理同样使用 4 位量化，并关闭生成缓存；生成速度会较慢。CPU 环境无需运行 `merge_params.py`。

模型推理示例如下：

![img.png](images/6_2.png)

## 总结

本项目中的代码包含大量的注释信息，帮助读者更容易的阅读代码、以及了解其原理。读者跑通代码的后，可以根据自己特定的任务，定向修改配置参数或代码，实现自己响应的功能。