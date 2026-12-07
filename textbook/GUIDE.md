# 怎样使用这本书

如果第一次学大模型，先给自己定一个具体目标：输入半句话，能说清楚模型最后一层的哪一行在预测下一个 token，并亲手检查答案。做完前四章，这个目标就能用代码验收。已经训练过模型的读者，可以按想解决的问题选入口。

## 三条阅读路线

| 我想解决的问题 | 建议顺序 | 可以带走的成果 |
| --- | --- | --- |
| 从 Python 基础走到第一个语言模型 | [分词和梯度](chapters/01-tokens-and-loss.md) → [注意力](chapters/02-causal-attention.md) → [位置和缓存](chapters/03-rope-and-cache.md) → [单层解码器](chapters/04-tiny-decoder.md) → [数据与优化](chapters/06-pretraining.md) | 检查张量形状，训练一个小模型，在留出组合上逐 token 生成 |
| 调试训练或部署中的模型 | [核心架构](chapters/05-efficient-architectures.md) → [预训练](chapters/06-pretraining.md) → [微调](chapters/07-adaptation.md) → [偏好训练](chapters/08-preferences.md) → [训练系统](chapters/09-training-systems.md) → [推理系统](chapters/10-inference.md) | 一组能定位标签错位、冻结错误、梯度归约和缓存问题的对照实验 |
| 做有证据的应用或研究 | [视觉语言模型](chapters/11-vision.md) → [检索和工具](chapters/12-agents.md) → [评估](chapters/13-evaluation.md) → [综合实验](chapters/14-capstone.md) → [技术报告](chapters/15-model-reading.md) | 一份带基线、失败样例和可复现设置的实验报告 |

每章建议分两遍。第一遍只拿纸笔，按例子预测一个数、一行张量或一段生成结果。第二遍运行脚本，一次只改一个因素。如果结果出乎意料，保存输入、掩码、目标和输出再读原实现。每章末尾有练习与参考解法，可先遮住答案复述一遍。

## 开始第一个实验

在完整仓库的根目录打开终端，或从网页「实验」下载整套实验并解压，在解压目录打开终端。以下路径从这个目录算起。第 01 章的分词、第 10 章的推理系统、第 12 章的工具和第 13 章的评估，只用 Python 标准库。

```bash
python3 textbook/labs/01-tokens-and-loss.py
```

完整实验的验证环境为 Python 3.11、PyTorch 2.10.0、Transformers 5.3.0。若尚未安装依赖，可在虚拟环境中安装一次。模型和样例数据由实验在本地生成，运行不需要 API key 或下载预训练权重。第 14 章读取文本工程的模型定义。整套实验包也把这份源码放在同一地址，用相同的命令即可运行。[MicroCortex 模型定义](../projects/MicroCortex/model/model_microcortex.py)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r textbook/requirements.txt
python textbook/labs/04-tiny-decoder.py
python textbook/labs/14-capstone.py
```

Windows PowerShell 可用 `py -3.11 -m venv .venv` 建环境，然后用 `.\.venv\Scripts\python.exe` 替代以上命令里的 python。只想读书时，可直接用浏览器打开网页包里的 index.html。[实验依赖版本](requirements.txt)

## 第一次遇到这些符号时

| 符号或术语 | 在代码中找什么 | 自己检查什么 |
| --- | --- | --- |
| B、T、D、V | batch 大小、序列长度、隐藏宽度、词表大小 | 输入 ID 为 [B,T]，输出 logits 为 [B,T,V] |
| token、embedding | 整数索引与查表后的浮点向量 | 改一个输入 ID，查出的向量是否随之改变 |
| logits、softmax、NLL | 未归一化分数、归一化概率、目标 token 的负对数概率 | 同一行的概率和为 1，给正确 token 更高概率时 NLL 下降 |
| mask | 可见性或监督位置 | 因果、填充、回答三种掩码的形状、极性和作用位置要分别确认 |
| Q、K、V | 当前查询、可匹配的键、按权重读取的值 | QK 转置积产生位置之间的分数，注意力概率再乘 V |
| 梯度、参数、优化器状态 | grad、model.parameters、优化器的动量等状态 | 冻结参数是否真的未更新，梯度累积的分母是否正确 |
| prefill、decode、KV cache | 整段提示词前向、逐 token 生成、跨步复用的状态 | 开关缓存后同一步 logits 的数值是否一致 |
| SFT、LoRA、DPO | 对回答做监督、低秩参数更新、偏好对损失 | 分开写清训练数据、可训练参数、目标函数 |

## 怎样判断自己学到了

基础阶段，试着不用看答案画出一个 batch 的右移标签、因果掩码和第一行注意力。训练阶段，能指出 LoRA 的哪些参数有梯度、DPO 如何比较两个回答、DDP 为什么会在每卡有效 token 数不等时出现分母问题。综合阶段，任选一个章节的改动，先写可被证伪的预测，再用一个成功样例和一个失败样例解释结果。

原工程依赖、训练语料和资源要求与教材的 CPU 小实验各自独立。本书的直接运行记录覆盖新实验与原文本模型的小配置；GPU 集群吞吐、完整语料预训练、多模态权重训练与机械臂真机效果需要各自的实验环境。查图示、长推导和原 notebook 可按主题进入笔记目录。复现完整模型可进入工程目录。记得原目录名时，资料索引会把它对应到现址和教材章节。[主题笔记](../notes/) · [完整工程](../projects/) · [原始笔记与教材对照](SOURCES.md)
