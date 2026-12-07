# 原始笔记与教材对照

这份索引覆盖整理前全部 39 个顶层资料目录。第一列保留历史名称，第二列链接到仓库中的现址；各行按教材阅读顺序排列。37 组手稿、图示与 notebook 归入主题笔记，两个完整模型归入工程目录。需要对照原始文件树时，可打开当时的提交。[主题笔记](../notes/) · [完整工程](../projects/) · [原始提交 b548515f31ba](https://github.com/HakunaSama/Stepwise_LLM_MicroCortex/tree/b548515f31ba76d5762a03a484e93b9eaeea25ad)

| 原目录名 | 目前位置 | 教材入口 | 建议打开后先找什么 |
| --- | --- | --- | --- |
| 数学基础 | [notes/数学与基础/mathematics/](../notes/数学与基础/mathematics/) | [01 从一段文字到一次参数更新](chapters/01-tokens-and-loss.md) | 用线性代数查投影与矩阵乘法，用微积分查链式法则，用概率笔记查条件概率。 |
| 基础中的基础！！！新手勿看 | [notes/数学与基础/pytorch/](../notes/数学与基础/pytorch/) | [01 从一段文字到一次参数更新](chapters/01-tokens-and-loss.md) | Tensor、Normalization、Dataset/DataLoader 和计算图四份基础笔记，适合配着梯度检查读。 |
| register_parameter和register_buffer的区别 | [notes/数学与基础/parameters-and-buffers/](../notes/数学与基础/parameters-and-buffers/) | [01 从一段文字到一次参数更新](chapters/01-tokens-and-loss.md) | 比较训练权重与跟随设备移动的缓存，读完对照 RoPE 频率表。 |
| 1.手写SelfAttention | [notes/模型架构/self-attention/](../notes/模型架构/self-attention/) | [02 让一个词读取前文](chapters/02-causal-attention.md) | 有图文、notebook 和 Python 草稿，读缩放、softmax 和加权求和。 |
| 2.手写MultiHeadAttention | [notes/模型架构/multi-head-attention/](../notes/模型架构/multi-head-attention/) | [02 让一个词读取前文](chapters/02-causal-attention.md) | notebook 里追踪拆头、转置、拼接的形状。 |
| 3.手写GroupQueryAttention | [notes/模型架构/grouped-query-attention/](../notes/模型架构/grouped-query-attention/) | [02 让一个词读取前文](chapters/02-causal-attention.md) | Python 脚本展示了多个 Q 头共享 KV 头的张量排列。 |
| 7.手写旋转位置编码 | [notes/模型架构/rotary-position-embedding/](../notes/模型架构/rotary-position-embedding/) | [03 给注意力加上距离，再缓存历史](chapters/03-rope-and-cache.md) | 笔记与 notebook 可对照二维旋转、频率和相对位置。 |
| 4.手写TransformerDecoder | [notes/模型架构/transformer-decoder/](../notes/模型架构/transformer-decoder/) | [04 训练一个能从前文找回答案的解码器](chapters/04-tiny-decoder.md) | 从单个注意力模块过渡到残差与前馈层。 |
| 5.手写基础版LLM | [notes/模型架构/basic-llm/](../notes/模型架构/basic-llm/) | [04 训练一个能从前文找回答案的解码器](chapters/04-tiny-decoder.md) | 基础版 LLM 与 MoE 的 notebook，可作为整模型组装练习。 |
| 6.手写MOE | [notes/模型架构/mixture-of-experts/](../notes/模型架构/mixture-of-experts/) | [05 拆开四种优化：缓存、显存读写、专家和预测目标](chapters/05-efficient-architectures.md) | 先读路由权重，再比较每个 token 活跃专家数与总专家数。 |
| 8.手写MLA | [notes/模型架构/multi-head-latent-attention/](../notes/模型架构/multi-head-latent-attention/) | [05 拆开四种优化：缓存、显存读写、专家和预测目标](chapters/05-efficient-architectures.md) | 两版 notebook、两份说明与测试草稿，对照低秩缓存和矩阵吸收。 |
| Flash Attention | [notes/推理与系统/flash-attention/](../notes/推理与系统/flash-attention/) | [05 拆开四种优化：缓存、显存读写、专家和预测目标](chapters/05-efficient-architectures.md) | 原理笔记以分块与中间量为主，第 05 章新增 CPU 数值对照。 |
| 手写MTP | [notes/模型架构/multi-token-prediction/](../notes/模型架构/multi-token-prediction/) | [05 拆开四种优化：缓存、显存读写、专家和预测目标](chapters/05-efficient-architectures.md) | 笔记讨论多 token 预测，第 05 章实验可检查不同预测步长对应的标签。 |
| 9.手写进阶版LLM | [notes/模型架构/advanced-llm/](../notes/模型架构/advanced-llm/) | [06 预训练：把一批文本变成一次可信的更新](chapters/06-pretraining.md) | train_llm_from_scratch 包含 tokenizer、预训练、SFT、DPO 的早期实现。 |
| Adam和AdamW优化器 | [notes/训练与对齐/adam-and-adamw/](../notes/训练与对齐/adam-and-adamw/) | [06 预训练：把一批文本变成一次可信的更新](chapters/06-pretraining.md) | 阅读权重衰减放在梯度内外的区别，手算一次参数更新。 |
| 11.手写MicroCortex的SFT | [notes/训练与对齐/sft/](../notes/训练与对齐/sft/) | [07 让模型学会回答：SFT、LoRA 与蒸馏](chapters/07-adaptation.md) | 查看对话模板、回答位置掩码与训练器。 |
| 12.手写MicroCortex的LoRA | [notes/训练与对齐/lora/](../notes/训练与对齐/lora/) | [07 让模型学会回答：SFT、LoRA 与蒸馏](chapters/07-adaptation.md) | 模型层与训练器成对阅读，检查层选择条件。 |
| 13.手写MicroCortex的DPO | [notes/训练与对齐/dpo/](../notes/训练与对齐/dpo/) | [08 从偏好到梯度：DPO、PPO 与 GRPO](chapters/08-preferences.md) | 偏好对数据集与 DPO notebook，可与整套工程中的 trainer 对照。 |
| 14.手写PPO | [notes/训练与对齐/ppo/](../notes/训练与对齐/ppo/) | [08 从偏好到梯度：DPO、PPO 与 GRPO](chapters/08-preferences.md) | 有奖励模型、PPO 脚本、小样本偏好/查询数据和强化学习梳理。 |
| 手写GRPO | [notes/训练与对齐/grpo/](../notes/训练与对齐/grpo/) | [08 从偏好到梯度：DPO、PPO 与 GRPO](chapters/08-preferences.md) | 从同一问题的多条回答理解组内优势，新实验可直接检查梯度方向。 |
| 手写分布式训练 | [notes/训练与对齐/distributed-training/](../notes/训练与对齐/distributed-training/) | [09 显存与并行：一次更新究竟占用了什么](chapters/09-training-systems.md) | 阅读数据并行和分片策略，用真实双进程 CPU 实验核对归约结果。 |
| 梯度检查点 | [notes/训练与对齐/gradient-checkpointing/](../notes/训练与对齐/gradient-checkpointing/) | [09 显存与并行：一次更新究竟占用了什么](chapters/09-training-systems.md) | 原理笔记对应重计算实验，留意哪些激活保留、哪些反向重算。 |
| 模型训练显存计算 | [notes/训练与对齐/training-memory/](../notes/训练与对齐/training-memory/) | [09 显存与并行：一次更新究竟占用了什么](chapters/09-training-systems.md) | 按权重、梯度、优化器状态和激活分账，记录精度与分片假设。 |
| 混合精度训练 | [notes/训练与对齐/mixed-precision/](../notes/训练与对齐/mixed-precision/) | [09 显存与并行：一次更新究竟占用了什么](chapters/09-training-systems.md) | 对照低精度范围、累积精度、损失缩放与溢出。 |
| 模型量化 | [notes/推理与系统/quantization/](../notes/推理与系统/quantization/) | [10 从一个输出词到一批请求：解码、量化与推理服务](chapters/10-inference.md) | 查看比例因子和量化粒度，再用分组权重实验量出重构误差。 |
| vLLM内部原理 | [notes/推理与系统/vllm/](../notes/推理与系统/vllm/) | [10 从一个输出词到一批请求：解码、量化与推理服务](chapters/10-inference.md) | 用页表、块分配与连续批处理解释服务，实验提供 CPU 页表模型。 |
| 15.多模态大模型前置知识 | [notes/多模态与智能体/vision-language-models/](../notes/多模态与智能体/vision-language-models/) | [11 一张图如何进入 MicroCortex-V](chapters/11-vision.md) | ViT、CLIP、MoCo、ALBEF、BLIP、Flamingo、BLIP-2、LLaVA、Llama 3.2 Vision 共九组图文。 |
| 16.手写终极版VLM-MicroCortex-V | [projects/MicroCortex-V/](../projects/MicroCortex-V/) | [11 一张图如何进入 MicroCortex-V](chapters/11-vision.md) | 从图像占位符读到视觉投影，再到图文预训练与 SFT 训练器。 |
| 18.基于多模态大模型MicroCortex-V的六轴机械臂具身智能 | [notes/多模态与智能体/embodied-intelligence/](../notes/多模态与智能体/embodied-intelligence/) | [11 一张图如何进入 MicroCortex-V](chapters/11-vision.md) | 原 README 记录硬件前提及待完成状态，可从静态图像的方位理解练起。 |
| function_call | [notes/多模态与智能体/function-calling/](../notes/多模态与智能体/function-calling/) | [12 让模型查资料、调工具，并带着证据回答](chapters/12-agents.md) | 有训练/推理 notebook，追踪工具消息格式与宿主执行。 |
| 20.MCP前置知识 | [notes/多模态与智能体/mcp/](../notes/多模态与智能体/mcp/) | [12 让模型查资料、调工具，并带着证据回答](chapters/12-agents.md) | MCP、ReAct、Function Calling、RAG 和 A2A 示例可按需要分开阅读。 |
| 手写基于LangChain和LangGraph的Agent | [notes/多模态与智能体/langgraph-agent/](../notes/多模态与智能体/langgraph-agent/) | [12 让模型查资料、调工具，并带着证据回答](chapters/12-agents.md) | 从 agent_part1.ipynb 进入，查看消息、状态和工具调用。 |
| 17.大模型评价指标 | [notes/评估与论文/evaluation/](../notes/评估与论文/evaluation/) | [13 模型学好了多少：损失、任务表现与误差分析](chapters/13-evaluation.md) | 原笔记包含 PPL、人工评测与基准集合，本书补入方向校正和配对实验。 |
| 10.手写终极版LLM-MicroCortex | [projects/MicroCortex/](../projects/MicroCortex/) | [14 毕业实验：训练自己的 MicroCortex，检查它学到了什么](chapters/14-capstone.md) | 整套文本模型、词表、数据处理、预训练、SFT、LoRA、DPO、蒸馏与部署源码。毕业实验直接导入其中的模型类。 |
| GPT系列 | [notes/评估与论文/gpt/](../notes/评估与论文/gpt/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 按上下文学习与评测协议阅读历史系列整理。 |
| Llama系列 | [notes/评估与论文/llama/](../notes/评估与论文/llama/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 按基座、后训练和具体模型版本查原报告。 |
| Gemini2.5技术报告 | [notes/评估与论文/gemini-2.5/](../notes/评估与论文/gemini-2.5/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 阅读历史技术报告，记录模型版本、输入形式与推理预算。 |
| MoR架构 | [notes/模型架构/mixture-of-recursions/](../notes/模型架构/mixture-of-recursions/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 用共享权重、执行深度和活跃 token 数三项分开解释效率。 |
| 大概念模型LCM | [notes/评估与论文/large-concept-models/](../notes/评估与论文/large-concept-models/) | [15 读懂技术报告：用一个可检验的问题读一篇论文](chapters/15-model-reading.md) | 原笔记保留了作者对句级概念的思考，可用编码重构实验检验其局限。 |

## 追溯旧版目录

早期 README 里有两个入口的拼写与当时的目录名不同，分别对应文本模型和 LangGraph Agent。如今可直接进入各自的目录查找模型定义、训练器或 notebook。[文本模型工程](../projects/MicroCortex/) · [LangGraph Agent 手稿](../notes/多模态与智能体/langgraph-agent/)
