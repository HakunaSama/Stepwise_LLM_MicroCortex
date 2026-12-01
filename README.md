# 一步一步学大模型 · MicroCortex

这份中文教材整理自我学习大模型时留下的手稿、图解、notebook，以及从零手写的 MicroCortex 和 MicroCortex-V。全书从“怎样让一个词预测下一个词”出发，走到训练、对齐、多模态、工具调用和评估。每章都有一个可在 CPU 运行的实验、可核对的结果，以及能回到原工程的源码入口。

**开始阅读**　[学习指南](textbook/GUIDE.md) · [直接读第 01 章](textbook/chapters/01-tokens-and-loss.md) · [下载离线网页版](textbook/web/microcortex-offline.zip?raw=true) · [查找原始笔记](textbook/SOURCES.md)

网页版支持全文搜索、章节内定位和实验源码下载。下载上面的轻量压缩包，解压后双击 `index.html` 即可。已经克隆本仓库的读者也可直接打开 `textbook/web/dist/index.html`。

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

## 先跑一个，再读源码

在仓库根目录运行第一条命令即可检查分词和损失，只需要 Python 标准库。装好学习指南中的 CPU 实验依赖后，第二条会直接实例化原工程中的文本模型，训练一个 17,456 参数的配置，用留出组合检验生成，并比较开关 KV 缓存后的结果。

```bash
python3 textbook/labs/01-tokens-and-loss.py
python3 textbook/labs/14-capstone.py
```

## 从教材回到手写工程

- [文本模型 MicroCortex](10.手写终极版LLM-MicroCortex/MicroCortex/) 包含 tokenizer、模型、数据、预训练、微调和部署实现。从第 14 章的微型配置回读原版，最容易把组件对应起来。
- [视觉语言模型 MicroCortex-V](16.手写终极版VLM-MicroCortex-V/MicroCortex_V/) 包含视觉投影、图文数据与训练器。第 11 章沿着一张图追踪代码中的形状变化。
- [原始资料索引](textbook/SOURCES.md) 按主题对照全部 39 个原资料目录。想找某张图、某个旧 notebook 或作者当时读论文的思考，可以从这里进去。

教材正文位于 `textbook/chapters/`。编辑正文或实验后，可按[阅读器构建说明](textbook/web/README.md)重新生成对应网站。
