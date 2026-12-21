本项目为书籍《大型语言模型实战指南：应用实践与场景落地》中第5章《大型语言模型SQL任务实战》实战部分代码-Text2SQL任务实战。

## 项目简介

本项目是基于DeepSeek Coder进行SQL生成任务进行的微调方法介绍。利用DeepSeek Coder模型从开源数据中进行数据构造，并进行模型微调。

项目主要结构如下：
- data：存放数据及数据处理的文件夹。
  - dev.jsonl：验证集数据。
  - train.jsonl：训练数据。
  - dusql_process.py：用于针对开源数据进行数据处理，生成训练集及验证集数据。
- finetune：模型训练的文件夹。
  - train_deepseek.py：使用DeepSeek Coder模型训练的函数。
- predict：推理所需的代码文件夹。
  - predict.py：利用已训练的模型进行模型生成的方法。

## 数据处理

数据预处理需要运行dusql_process.py文件，会在data文件夹中生成训练集和测试集文件。

命令如下：

```shell
cd data

python dusql_process.py
```
本次微调主要针对[dusql数据](https://aistudio.baidu.com/datasetdetail/102167) 进行应用，并且由于当前dusql数据中，表格信息以中文为主，因此本次我们还将采用翻译模型对数据中的表格字段信息进行翻译，翻译器可以使用开源中-英翻译模型。


本项目中采用huggiFace中的 [Helsinki-NLP/opus-mt-zh-en](https://huggingface.co/Helsinki-NLP/opus-mt-zh-en)

翻译模型默认从 `model/opus-mt-zh-en` 加载。使用 CPU 时，推理线程数默认为可用逻辑 CPU 数与 8 的较小值；可通过 `--cpu_threads` 调整，例如 `python dusql_process.py --cpu_threads 8`。数据目录和模型目录可分别通过 `--sql_home_path` 和 `--translation_model_path` 指定。安装项目依赖时需包含 `requirements.txt` 中的 SentencePiece 和 Sacremoses。

## 模型微调

训练脚本默认使用 `model/deepseek-coder-1.3b-base` 和 `data/dusql/llm_train_zh.json`，将 LoRA 适配器保存到 `finetune/saved_files`。运行前请先生成训练数据并安装项目依赖。

针对 8 核 CPU 和 32 GB 内存，默认使用 FP32、批次大小 1、梯度累积 8 步及梯度检查点；CPU 训练会比较慢。默认线程数为逻辑 CPU 数与 8 的较小值，可以通过 `--cpu_threads` 调整。模型路径、数据路径、输出目录和最大序列长度均可通过命令行修改，例如在项目根目录执行：

```shell
cd finetune

python train_deepseek.py --cpu_threads 8 --output_dir ./finetune/saved_files
```

长序列会显著增加内存使用和训练时间；可使用 `--model_max_length` 调整，但过短可能截断问题或 SQL 答案。

## 模型推理

模型融合执行命令：
```shell
cd predict
python predict.py --model_path "your_model_path"
```
## 总结

本项目中的代码包含大量的注释信息，帮助读者更容易的阅读代码、以及了解其原理。读者跑通代码的后，可以根据自己特定的任务，定向修改配置参数或代码，实现自己响应的功能。