# 原始笔记与教材对照

这份索引覆盖整理所依据的提交 `b548515f31ba` 中全部 39 个顶层资料目录。按主题找到原手稿、图示、notebook 和工程，再看对应章节如何用小实验检验它。原目录保留了学习过程，不同阶段的同名模型可能有不同实现。

| 原始资料 | 教材入口 | 建议打开后先找什么 |
| --- | --- | --- |
| [数学基础](../%E6%95%B0%E5%AD%A6%E5%9F%BA%E7%A1%80/) | [01 从一段文字到一次参数更新](chapters/01-tokens-and-loss.md) | 用线性代数查投影与矩阵乘法，用微积分查链式法则，用概率笔记查条件概率。 |
| [基础中的基础！！！新手勿看](../%E5%9F%BA%E7%A1%80%E4%B8%AD%E7%9A%84%E5%9F%BA%E7%A1%80%EF%BC%81%EF%BC%81%EF%BC%81%E6%96%B0%E6%89%8B%E5%8B%BF%E7%9C%8B/) | [01 从一段文字到一次参数更新](chapters/01-tokens-and-loss.md) | Tensor、Normalization、Dataset/DataLoader 和计算图四份基础笔记，适合配着梯度检查读。 |
| [register_parameter和register_buffer的区别](../register_parameter%E5%92%8Cregister_buffer%E7%9A%84%E5%8C%BA%E5%88%AB/) | [01 从一段文字到一次参数更新](chapters/01-tokens-and-loss.md) | 比较训练权重与跟随设备移动的缓存，读完对照 RoPE 频率表。 |
| [1.手写SelfAttention](../1.%E6%89%8B%E5%86%99SelfAttention/) | [02 让一个词读取前文](chapters/02-causal-attention.md) | 有图文、notebook 和 Python 草稿，读缩放、softmax 和加权求和。 |
| [2.手写MultiHeadAttention](../2.%E6%89%8B%E5%86%99MultiHeadAttention/) | [02 让一个词读取前文](chapters/02-causal-attention.md) | notebook 里追踪拆头、转置、拼接的形状。 |
| [3.手写GroupQueryAttention](../3.%E6%89%8B%E5%86%99GroupQueryAttention/) | [02 让一个词读取前文](chapters/02-causal-attention.md) | Python 脚本展示了多个 Q 头共享 KV 头的张量排列。 |
| [7.手写旋转位置编码](../7.%E6%89%8B%E5%86%99%E6%97%8B%E8%BD%AC%E4%BD%8D%E7%BD%AE%E7%BC%96%E7%A0%81/) | [03 给注意力加上距离，再缓存历史](chapters/03-rope-and-cache.md) | 笔记与 notebook 可对照二维旋转、频率和相对位置。 |
| [4.手写TransformerDecoder](../4.%E6%89%8B%E5%86%99TransformerDecoder/) | [04 训练一个能从前文找回答案的解码器](chapters/04-tiny-decoder.md) | 从单个注意力模块过渡到残差与前馈层。 |
| [5.手写基础版LLM](../5.%E6%89%8B%E5%86%99%E5%9F%BA%E7%A1%80%E7%89%88LLM/) | [04 训练一个能从前文找回答案的解码器](chapters/04-tiny-decoder.md) | 基础版 LLM 与 MoE 的 notebook，可作为整模型组装练习。 |
| [6.手写MOE](../6.%E6%89%8B%E5%86%99MOE/) | [05 拆开四种优化：缓存、显存读写、专家和预测目标](chapters/05-efficient-architectures.md) | 先读路由权重，再比较每个 token 活跃专家数与总专家数。 |
| [8.手写MLA](../8.%E6%89%8B%E5%86%99MLA/) | [05 拆开四种优化：缓存、显存读写、专家和预测目标](chapters/05-efficient-architectures.md) | 两版 notebook、两份说明与测试草稿，对照低秩缓存和矩阵吸收。 |
| [Flash Attention](../Flash%20Attention/) | [05 拆开四种优化：缓存、显存读写、专家和预测目标](chapters/05-efficient-architectures.md) | 原理笔记以分块与中间量为主，第 05 章新增 CPU 数值对照。 |
| [手写MTP](../%E6%89%8B%E5%86%99MTP/) | [05 拆开四种优化：缓存、显存读写、专家和预测目标](chapters/05-efficient-architectures.md) | 笔记讨论多 token 预测，第 05 章实验可检查不同预测步长对应的标签。 |
| [9.手写进阶版LLM](../9.%E6%89%8B%E5%86%99%E8%BF%9B%E9%98%B6%E7%89%88LLM/) | [06 预训练：把一批文本变成一次可信的更新](chapters/06-pretraining.md) | train_llm_from_scratch 包含 tokenizer、预训练、SFT、DPO 的早期实现。 |
| [Adam和AdamW优化器](../Adam%E5%92%8CAdamW%E4%BC%98%E5%8C%96%E5%99%A8/) | [06 预训练：把一批文本变成一次可信的更新](chapters/06-pretraining.md) | 阅读权重衰减放在梯度内外的区别，手算一次参数更新。 |
| [11.手写MicroCortex的SFT](../11.%E6%89%8B%E5%86%99MicroCortex%E7%9A%84SFT/) | [07 让模型学会回答：SFT、LoRA 与蒸馏](chapters/07-adaptation.md) | 查看对话模板、回答位置掩码与训练器。 |
| [12.手写MicroCortex的LoRA](../12.%E6%89%8B%E5%86%99MicroCortex%E7%9A%84LoRA/) | [07 让模型学会回答：SFT、LoRA 与蒸馏](chapters/07-adaptation.md) | 模型层与训练器成对阅读，检查层选择条件。 |
| [13.手写MicroCortex的DPO](../13.%E6%89%8B%E5%86%99MicroCortex%E7%9A%84DPO/) | [08 从偏好到梯度：DPO、PPO 与 GRPO](chapters/08-preferences.md) | 偏好对数据集与 DPO notebook，可与整套工程中的 trainer 对照。 |
| [14.手写PPO](../14.%E6%89%8B%E5%86%99PPO/) | [08 从偏好到梯度：DPO、PPO 与 GRPO](chapters/08-preferences.md) | 有奖励模型、PPO 脚本、小样本偏好/查询数据和强化学习梳理。 |
| [手写GRPO](../%E6%89%8B%E5%86%99GRPO/) | [08 从偏好到梯度：DPO、PPO 与 GRPO](chapters/08-preferences.md) | 从同一问题的多条回答理解组内优势，新实验可直接检查梯度方向。 |
| [手写分布式训练](../%E6%89%8B%E5%86%99%E5%88%86%E5%B8%83%E5%BC%8F%E8%AE%AD%E7%BB%83/) | [09 显存与并行：一次更新究竟占用了什么](chapters/09-training-systems.md) | 阅读数据并行和分片策略，用真实双进程 CPU 实验核对归约结果。 |
| [梯度检查点](../%E6%A2%AF%E5%BA%A6%E6%A3%80%E6%9F%A5%E7%82%B9/) | [09 显存与并行：一次更新究竟占用了什么](chapters/09-training-systems.md) | 原理笔记对应重计算实验，留意哪些激活保留、哪些反向重算。 |
| [模型训练显存计算](../%E6%A8%A1%E5%9E%8B%E8%AE%AD%E7%BB%83%E6%98%BE%E5%AD%98%E8%AE%A1%E7%AE%97/) | [09 显存与并行：一次更新究竟占用了什么](chapters/09-training-systems.md) | 按权重、梯度、优化器状态和激活分账，记录精度与分片假设。 |
| [混合精度训练](../%E6%B7%B7%E5%90%88%E7%B2%BE%E5%BA%A6%E8%AE%AD%E7%BB%83/) | [09 显存与并行：一次更新究竟占用了什么](chapters/09-training-systems.md) | 对照低精度范围、累积精度、损失缩放与溢出。 |
| [模型量化](../%E6%A8%A1%E5%9E%8B%E9%87%8F%E5%8C%96/) | [10 从一个输出词到一批请求：解码、量化与推理服务](chapters/10-inference.md) | 查看比例因子和量化粒度，再用分组权重实验量出重构误差。 |
| [vLLM内部原理](../vLLM%E5%86%85%E9%83%A8%E5%8E%9F%E7%90%86/) | [10 从一个输出词到一批请求：解码、量化与推理服务](chapters/10-inference.md) | 用页表、块分配与连续批处理解释服务，实验提供 CPU 页表模型。 |
| [15.多模态大模型前置知识](../15.%E5%A4%9A%E6%A8%A1%E6%80%81%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%89%8D%E7%BD%AE%E7%9F%A5%E8%AF%86/) | [11 一张图如何进入 MicroCortex-V](chapters/11-vision.md) | ViT、CLIP、MoCo、ALBEF、BLIP、Flamingo、BLIP-2、LLaVA、Llama 3.2 Vision 共九组图文。 |
| [16.手写终极版VLM-MicroCortex-V](../16.%E6%89%8B%E5%86%99%E7%BB%88%E6%9E%81%E7%89%88VLM-MicroCortex-V/) | [11 一张图如何进入 MicroCortex-V](chapters/11-vision.md) | 从图像占位符读到视觉投影，再到图文预训练与 SFT 训练器。 |
| [18.基于多模态大模型MicroCortex-V的六轴机械臂具身智能](../18.%E5%9F%BA%E4%BA%8E%E5%A4%9A%E6%A8%A1%E6%80%81%E5%A4%A7%E6%A8%A1%E5%9E%8BMicroCortex-V%E7%9A%84%E5%85%AD%E8%BD%B4%E6%9C%BA%E6%A2%B0%E8%87%82%E5%85%B7%E8%BA%AB%E6%99%BA%E8%83%BD/) | [11 一张图如何进入 MicroCortex-V](chapters/11-vision.md) | 原 README 记录硬件前提及待完成状态，可从静态图像的方位理解练起。 |
| [function_call](../function_call/) | [12 让模型查资料、调工具，并带着证据回答](chapters/12-agents.md) | 有训练/推理 notebook，追踪工具消息格式与宿主执行。 |
| [20.MCP前置知识](../20.MCP%E5%89%8D%E7%BD%AE%E7%9F%A5%E8%AF%86/) | [12 让模型查资料、调工具，并带着证据回答](chapters/12-agents.md) | MCP、ReAct、Function Calling、RAG 和 A2A 示例可按需要分开阅读。 |
| [手写基于LangChain和LangGraph的Agent](../%E6%89%8B%E5%86%99%E5%9F%BA%E4%BA%8ELangChain%E5%92%8CLangGraph%E7%9A%84Agent/) | [12 让模型查资料、调工具，并带着证据回答](chapters/12-agents.md) | 从 agent_part1.ipynb 进入，查看消息、状态和工具调用。 |
| [17.大模型评价指标](../17.%E5%A4%A7%E6%A8%A1%E5%9E%8B%E8%AF%84%E4%BB%B7%E6%8C%87%E6%A0%87/) | [13 模型学好了多少：损失、任务表现与误差分析](chapters/13-evaluation.md) | 原笔记包含 PPL、人工评测与基准集合，本书补入方向校正和配对实验。 |
| [10.手写终极版LLM-MicroCortex](../10.%E6%89%8B%E5%86%99%E7%BB%88%E6%9E%81%E7%89%88LLM-MicroCortex/) | [14 毕业实验：训练自己的 MicroCortex，检查它学到了什么](chapters/14-capstone.md) | 整套文本模型、词表、数据处理、预训练、SFT、LoRA、DPO、蒸馏与部署源码。毕业实验直接导入其中的模型类。 |
| [GPT系列](../GPT%E7%B3%BB%E5%88%97/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 按上下文学习与评测协议阅读历史系列整理。 |
| [Llama系列](../Llama%E7%B3%BB%E5%88%97/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 按基座、后训练和具体模型版本查原报告。 |
| [Gemini2.5技术报告](../Gemini2.5%E6%8A%80%E6%9C%AF%E6%8A%A5%E5%91%8A/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 阅读历史技术报告，记录模型版本、输入形式与推理预算。 |
| [MoR架构](../MoR%E6%9E%B6%E6%9E%84/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 用共享权重、执行深度和活跃 token 数三项分开解释效率。 |
| [大概念模型LCM](../%E5%A4%A7%E6%A6%82%E5%BF%B5%E6%A8%A1%E5%9E%8BLCM/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 原笔记保留了作者对句级概念的思考，可用编码重构实验检验其局限。 |

## 原笔记中的两个入口修正

旧目录中的第 10 项链接拼写与磁盘路径不同，第 19 项所写的目录也与实际 Agent 文件夹名称不同。上表已指向实际文件夹，书内章节还会尽量给出具体脚本或 notebook。原草稿的代码行为与教材实验有差别时，以章节中的对照说明和可执行实验为准。
