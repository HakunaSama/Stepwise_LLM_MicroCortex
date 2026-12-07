# 🤖 MicroCortex - 轻量级大语言模型

## 📖 项目简介

- 此项目收到MiniMind项目启发，将之前所学习内容全部应用起来，从0开始构建轻量大模型。
- MicroCortex模型架构使用完全从零开始构建构建的旋转位置编码、RMS归一化、共享混合专家(MoE)、多头潜在注意力(MLA)、混合精度训练，这些技术原理大部分在前面都有对应章节的详细讲解，如果你直接从当前开始看起，并且对某一部分内容具有疑惑，请参考前面章节的详细讲解。当前项目只进行预训练，监督微调(SFT)、LoRA微调、直接偏好学习(DPO)、模型蒸馏算法请在学习完本项目后往后继续学习。
- MicroCortex项目所有核心代码均从0开始使用pytorch原生构建，不依赖第三方库提供的抽象接口
- MicroCortex同时扩展了视觉多模态模型：MicroCortex-V。

## 📁 项目结构

该项目中大部分都有同名的.py、.ipynb文件对，其中.ipynb具备更加详细的注释，学习时请先阅读.ipynb文件，运行时请使用.py文件

## 📊 数据集

### 预训练数据
本项目预训练数据集采用的是MiniMind项目所提供的开源预训练数据集：[数据集下载链接](https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files)（创建./dataset目录）并放到./dataset下

## 📚 学习指南

### 项目文件阅读顺序

1. [model_microcortex.ipynb](model/model_microcortex.ipynb) - MicroCortex模型及其配置类的定义，使用了MoE、MLA架构
2. [llm_pretrain_dataset.py](dataset/llm_pretrain_dataset.py) - 预训练数据集文件，这个比较简单
3. [train_pretrain.ipynb](trainer/train_pretrain.ipynb) - MicroCortex模型的训练流程，其中包括wandb的使用，ddp分布式训练的使用

## 🚀 快速开始

### 环境准备

在仓库根目录打开终端，把训练语料放入 `projects/MicroCortex/dataset/`，然后进入文本工程安装依赖。

```shell
cd projects/MicroCortex
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 模型训练

以下命令从文本工程目录执行。训练器按 `trainer/` 作为当前目录读取 `../model/` 和 `../dataset/`。如果想先在 CPU 上跑一个只用合成数据的例子，可以从[教材毕业实验](../../textbook/chapters/14-capstone.md)开始。

#### 1. 预训练
执行train_pretrain.py文件进行预训练，得到训练文件pretrain_512.pth

```shell
(cd trainer && python train_pretrain.py)
```

#### 2. 指令微调
用训练得到的pretrain_512.pth权重进行指令微调，得到微调模型full_sft_512.pth

```shell
(cd trainer && python train_full_sft.py)
```

#### 3. 强化学习
```shell
(cd trainer && python train_dpo.py)
```

### 模型评估

测试模型效果

```shell
python eval_model.py --model_mode 1 # 默认为0：测试pretrain模型效果，设置为1：测试full_sft模型效果
```
