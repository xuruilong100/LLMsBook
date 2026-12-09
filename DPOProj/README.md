本项目为书籍《大型语言模型实战指南：应用实践与场景落地》中第3章《基于DPO的偏好对齐实战》实战部分代码-DPO任务实战。

## 项目简介
针对知乎问答的偏好对齐数据集，运用DPO算法对生成结果进行干预，使其生成结果更具有点赞倾向。

项目主要结构如下：
- data：对齐数据集
    -  zhihu_3k_rlfh.tsv
- model：模型文件夹
- data_set.py：模型所需数据类文件
- train.py：模型训练文件

## 环境配置
模型训练或推理所需环境，请参考requirements.txt文件。本项目使用CPU版PyTorch和FP32进行训练，无需CUDA或bitsandbytes；CPU训练速度较慢且需要较多内存。

## 下载模型
运行 `python download_model.py` 下载官方 TinyLlama-1.1B-Chat-v0.6 PyTorch 权重和分词器，保存至 `model/TinyLlama-1.1B-Chat-v0.6-pytorch`。脚本默认使用 Hugging Face 镜像，可以通过环境变量 `HF_ENDPOINT` 指定其他端点。下载中断后重新运行即可继续。

## 模型训练
模型训练需要运行train.py文件

命令如下：
```shell
python train.py
```
注意：当服务器资源不同或读者更换数据等时，可以在模型训练时修改响应参数，详细参数说明见代码或阅读书3.3.3小节。


## 总结
本项目中的代码包含大量的注释信息，帮助读者更容易的阅读代码、以及了解其原理。读者跑通代码的后，可以根据自己特定的任务，定向修改配置参数或代码，实现自己响应的功能。