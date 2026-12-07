# 手写模型工程

| 工程 | 阅读入口 | 配套实验 |
| --- | --- | --- |
| [MicroCortex 文本模型](MicroCortex/) | 从[模型定义](MicroCortex/model/model_microcortex.py)跟踪输入 ID、注意力层和语言模型输出，再看[预训练器](MicroCortex/trainer/train_pretrain.py)如何计算损失。 | [第 14 章](../textbook/chapters/14-capstone.md)直接导入这个工程的模型类，在 CPU 上训练并检验生成与缓存。 |
| [MicroCortex-V 视觉语言模型](MicroCortex-V/) | 从[视觉投影和模型前向](MicroCortex-V/model/model_microcortex_v.py)出发，对照[图文数据集](MicroCortex-V/dataset/vlm_dataset.py)查看图像占位符怎样进入文本。 | [第 11 章](../textbook/chapters/11-vision.md)有可在 CPU 上做的 patch、占位符和视觉问答实验。 |

两个工程各有自己的 `model/`、`dataset/` 和 `trainer/`。早期手写模块、训练摘录以及论文笔记可在[主题资料](../notes/)中查阅。
