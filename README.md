# 一步一步学大模型 · MicroCortex

**[在线阅读教材](https://hakunasama.github.io/Stepwise_LLM_MicroCortex/)** · [从第一章开始](https://hakunasama.github.io/Stepwise_LLM_MicroCortex/01-tokens-and-loss.html) · [下载离线版](textbook/web/microcortex-offline.zip?raw=true)

这本书整理自我从零手写 MicroCortex 和 MicroCortex-V 时留下的学习笔记。在 **15 章、17 个 CPU 实验**里，你会跟着一段文字走完分词、训练和生成，弄清模型怎样利用前文预测下一个词。读到多模态部分，你还可以训练一个颜色问答器，交换两张图，检查它的答案会不会跟着变。

## 仓库导航

| 目录 | 从这里可以找到什么 |
| --- | --- |
| [textbook/](textbook/) | 按顺序阅读 15 章教材，运行配套实验，或打开离线网页。初学者可从[学习指南](textbook/GUIDE.md)开始。 |
| [notes/](notes/) | 按主题查找手写推导、图示和 notebooks。想用旧目录名定位一篇材料，可查[原名与现址对照](textbook/SOURCES.md)。 |
| [projects/](projects/) | 阅读完整工程。文本模型 [MicroCortex](projects/MicroCortex/) 串联预训练、微调和生成，视觉语言模型 [MicroCortex-V](projects/MicroCortex-V/) 增加了图像编码与投影。 |

## 从这里开始

| 你想怎么学 | 从哪里开始 |
| --- | --- |
| 在 GitHub 或手机上直接读 | 打开[第 01 章](textbook/chapters/01-tokens-and-loss.md)。如果已经学过注意力，可以从下方目录选择训练、推理或多模态章节。 |
| 用浏览器离线读、搜全书 | [下载离线网页版](textbook/web/microcortex-offline.zip?raw=true)，解压后双击 `index.html`。按 `/` 可搜索到具体小节。 |
| 边读边运行 | [下载整套实验](textbook/web/dist/labs.zip?raw=true)，解压后即可按下方命令开始。包内包含实验脚本、依赖清单和毕业实验所需的原版模型定义。 |
| 找以前的笔记或 notebook | [原始资料索引](textbook/SOURCES.md)列出了原仓库 39 个资料目录的现址及对应章节。[学习指南](textbook/GUIDE.md)提供三条阅读路线。 |

已经克隆仓库的读者，可以直接用浏览器打开 `textbook/web/dist/index.html`。教材正文、公式、全文搜索和实验源码都可离线使用。研究笔记里的推导也可以直接在网页里读。[阅读含公式的原始笔记](https://hakunasama.github.io/Stepwise_LLM_MicroCortex/sources.html#original-notes)

## 课程目录

### 从文本到 Transformer

| 章节 | 本章完成什么 |
| --- | --- |
| [01 从一段文字到一次参数更新](textbook/chapters/01-tokens-and-loss.md) | 用微型分词器、右移标签和手算梯度，解释模型从哪里得到学习信号。 |
| [02 让一个词读取前文](textbook/chapters/02-causal-attention.md) | 用改写未来输入的对照，验证因果掩码；再比较 MHA、GQA 和 MQA。 |
| [03 给注意力加上距离，再缓存历史](textbook/chapters/03-rope-and-cache.md) | 手画二维旋转，检查用缓存增量计算的结果与整段计算是否一致。 |
| [04 训练一个能从前文找回答案的解码器](textbook/chapters/04-tiny-decoder.md) | 训练一个单层 Transformer，在未见过的颜色组合上生成答案。 |
| [05 拆开四种优化：缓存、显存读写、专家和预测目标](textbook/chapters/05-efficient-architectures.md) | 分块计算注意力、交换矩阵乘顺序、统计专家负载并验证多步标签。 |

### 训练、对齐与推理

| 章节 | 本章完成什么 |
| --- | --- |
| [06 预训练：把一批文本变成一次可信的更新](textbook/chapters/06-pretraining.md) | 拆分文档、屏蔽填充、用 AdamW 训练，再解释留出集上的损失。 |
| [07 让模型学会回答：SFT、LoRA 与蒸馏](textbook/chapters/07-adaptation.md) | 追踪回答掩码、低秩更新与教师分布，检查 LoRA 合并后的输出。 |
| [08 从偏好到梯度：DPO、PPO 与 GRPO](textbook/chapters/08-preferences.md) | 把偏好对、旧策略比值与组内相对奖励分别写成可检查的目标。 |
| [09 显存与并行：一次更新究竟占用了什么](textbook/chapters/09-training-systems.md) | 为训练内存分账，用重计算与双进程 CPU 对照检查梯度。 |
| [10 从一个输出词到一批请求：解码、量化与推理服务](textbook/chapters/10-inference.md) | 用采样、分组量化与缓存页表解释解码服务的质量和成本。 |

### 多模态、应用与评估

| 章节 | 本章完成什么 |
| --- | --- |
| [11 一张图如何进入 MicroCortex-V](textbook/chapters/11-vision.md) | 展开图像 patch，对照图文匹配与视觉特征插入语言模型的过程。 |
| [12 让模型查资料、调工具，并带着证据回答](textbook/chapters/12-agents.md) | 从检索词项走到工具调用、证据返回与拒答，保留每一步轨迹。 |
| [13 模型学好了多少：损失、任务表现与误差分析](textbook/chapters/13-evaluation.md) | 在同一组问题上比较 PPL、EM、F1 与配对重采样。 |

### 综合实践与研究阅读

| 章节 | 本章完成什么 |
| --- | --- |
| [14 毕业实验：训练自己的 MicroCortex，检查它学到了什么](textbook/chapters/14-capstone.md) | 直接训练仓库里的 MicroCortex 类，核对权重重载、缓存与泛化。 |
| [15 读懂技术报告：用一个可检验的问题读一篇论文](textbook/chapters/15-model-reading.md) | 区分参数数量与动态计算，带着可检验的主张阅读模型报告。 |

## 先跑一个实验

在仓库根目录或实验包的解压目录打开终端。第一个实验只用 Python 标准库，能看到分词器合并了哪两个符号，再检查模型给正确词的概率如何变成损失。

```bash
python3 textbook/labs/01-tokens-and-loss.py
```

想训练仓库里的原版 MicroCortex，可以接着运行毕业实验。下面的命令适用于装有 Python 3.11 的 macOS 和 Linux。Windows 操作见[学习指南](textbook/GUIDE.md)。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r textbook/requirements.txt
python textbook/labs/14-capstone.py
python textbook/labs/14-capstone.py --objective suffix
```

两次训练使用同一个 17,456 参数模型、同一批符号序列和同一个随机种子，只改变哪些位置参与计算损失。在已验证的 CPU 环境中，两次都答对了全部 40 个训练组合；对 16 个留出组合，全句训练完整答对 0 个，只监督后缀完整答对 4 个。你可以在[第 14 章](textbook/chapters/14-capstone.md)逐项核对生成样例、逐位置命中数和缓存误差。

## 从教材回到手写工程

- [文本模型 MicroCortex](projects/MicroCortex/) 包含 tokenizer、模型、数据、预训练、微调和部署实现。从第 14 章的微型配置回读原版，最容易把组件对应起来。
- [视觉语言模型 MicroCortex-V](projects/MicroCortex-V/) 包含视觉投影、图文数据与训练器。第 11 章沿着一张图追踪代码中的形状变化。
- [原始资料索引](textbook/SOURCES.md) 按主题对照全部 39 个原资料目录。想找某张图、某个旧 notebook 或作者当时读论文的思考，可以从这里进去。

教材正文位于 `textbook/chapters/`。编辑正文或实验后，可按[阅读器构建说明](textbook/web/README.md)重新生成对应网站。
