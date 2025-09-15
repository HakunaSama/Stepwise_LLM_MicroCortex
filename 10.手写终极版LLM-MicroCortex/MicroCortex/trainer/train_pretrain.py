"""
MicroCortex 语言模型预训练脚本（带详细中文注释）。
本脚本演示了如何使用 PyTorch + Transformers 来预训练一个自定义的 MicroCortexCausalLanguageModel，
并支持分布式数据并行（DDP）训练、 梯度累积、自动混合精度 (AMP)、学习率余弦退火以及按间隔保存检查点。
"""

####一、导入相关包

import os
import sys

# 将项目根目录 (trainer/..) 加入 Python 模块搜索路径，
# 以便能够 import 本地包，例如 `model`、`dataset` 等。
__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse  # 命令行参数解析
import time  # 计时
import math  # 数学函数（余弦退火）
import warnings  # 过滤警告信息

import torch
import torch.distributed as dist  # 提供跨进程/跨机器/跨GPU
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel  # 用来将模型复制到多张gpu进行并行训练
from torch.utils.data import DataLoader, DistributedSampler
from contextlib import nullcontext  # 用于在 CPU 上禁用 autocast，autocast会自动切换计算精度(AMP)，但是在CPU下AMP没有优势，要禁止

from transformers import AutoTokenizer

from model.model_microcortex import MicroCortexConfig, MicroCortexForCausalLM, MicroCortexRotaryEmbedding
from dataset.llm_pretrain_dataset import PretrainDataset

# 关闭不必要的警告输出（如 FP16 溢出等）
warnings.filterwarnings('ignore')

####二、相关的工具函数
#日志打印函数：只有在非 DDP 或 rank=0 的进程打印，也就是在分布式计算中的主进程
def Logger(content):
    # 如果是没有开启ddp或者是第一个进程，则打印log
    if not ddp or dist.get_rank() == 0:
        print(content)

#余弦退火学习率调整（带warmup/10起始）
def get_lr(current_step, total_steps, lr):
    return lr / 10 + 0.5 * lr * (1 + math.cos(math.pi * current_step / total_steps))

####三、单个epoch的训练逻辑
#模型与tokenizer的初始化
def init_model(lm_config):
    tokenizer = AutoTokenizer.from_pretrained('../model/')
    model = MicroCortexForCausalLM(lm_config).to(args.device)
    Logger(f'LLM可训练总参数量:{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}百万')
    return model, tokenizer


#分布式初始化，torchrun环境变量自动注入
def init_distributed_mode():
    # 如果没有开启ddp就什么都不用做
    if not ddp: return
    global ddp_local_rank, DEVICE

    dist.init_process_group(backend="nccl")
    ddp_rank = int(os.environ["RANK"])
    # 读取当前进程在所有训练进程中的编号，用来区分不同进程使用哪张卡
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    # 读取总共启动了多少个训练进程
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    # 根据ddp_local_rank构造要使用的CUDA设备字符串，例如"cuda:0""cuda:1"
    DEVICE = f"cuda:{ddp_local_rank}"
    # 把当前进程的默认cuda设备设置为DEVICE，之后所有不显式指定设备的.cuda()、to(DEVICE)调用都会默认使用这张GPU
    torch.cuda.set_device(DEVICE)

#单个epoch的训练
def train_epoch(epoch, wandb):
    # 定义损失函数，使用token-level交叉熵，不在这里求平均，因为要在后面乘以loss_mask
    loss_fct = nn.CrossEntropyLoss(reduction='none')
    start_time = time.time()
    # 从数据集中取出一个batch的X，Y，loss_mask，lossmask和padding是对应的
    for step, (X, Y, loss_mask, attn_mask) in enumerate(train_loader):
        # 将batch数据全部搬到指定设备上
        X = X.to(args.device)  # [batch_size, seq_len-1]
        Y = Y.to(args.device)  # [batch_size, seq_len-1]
        loss_mask = loss_mask.to(args.device)  # [batch_size, seq_len-1]
        attn_mask = attn_mask.to(args.device)  # [batch_size, seq_len-1]

        # 计算并设置学习率（step级别）
        lr = get_lr(epoch * iter_per_epoch + step, args.epochs * iter_per_epoch, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with ctx:
            # 前向传播
            res = model(input_ids=X, attention_mask=attn_mask)
            # 计算tokenlevel的交叉熵损失
            loss = loss_fct(res.logits.view(-1, res.logits.size(-1)), Y.view(-1)).view(Y.size())
            # 只统计非padding区域的token_level级别交叉熵，然后求平均
            loss = (loss * loss_mask).sum() / loss_mask.sum()
            # 获取aux_loss
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                aux_loss = model.module.aux_loss
            else:
                aux_loss = model.aux_loss
            # 损失加上MoE的正则loss
            loss += aux_loss
            # 当前minibatch的梯度，要除以batch/minibatch
            loss = loss / args.accumulation_steps

        # 自动混合精度训练，把反向传播前的loss乘以放大因子，来避免(FP16/BP16)下的下溢出
        scaler.scale(loss).backward()

        # 每 accumulation_steps 个 minibatch 更新一下权重
        if (step + 1) % args.accumulation_steps == 0:
            # 梯度除以放大因子，将梯度恢复到真实尺度
            scaler.unscale_(optimizer)
            # 裁剪过大梯度
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            # 执行优化器更新参数并且更新scaler
            scaler.step(optimizer)
            scaler.update()

            # 清空梯度节约显存
            optimizer.zero_grad(set_to_none=True)

        # 日志打印与wandb可视化
        if step % args.log_interval == 0:
            spend_time = time.time() - start_time
            Logger(
                'Epoch:[{}/{}]({}/{}) loss:{:.3f} lr:{:.12f} epoch_Time:{}min:'.format(
                    epoch + 1,
                    args.epochs,
                    step,
                    iter_per_epoch,
                    loss.item() * args.accumulation_steps,
                    optimizer.param_groups[-1]['lr'],
                    spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60
                )
            )

            # 同步到wandb，只有没有开启ddp或者是第一个进程才同步到wandb
            if (wandb is not None) and (not ddp or dist.get_rank() == 0):
                wandb.log(
                    {
                        "loss": loss.item() * args.accumulation_steps,
                        "lr": optimizer.param_groups[-1]['lr'],
                        "epoch_Time": spend_time / (step + 1) * iter_per_epoch // 60 - spend_time // 60
                    }
                )

        # 存储模型权重，只有没有开启ddp或者第一个进程时才保存模型权重
        if (step + 1) % args.save_interval == 0 and (not ddp or dist.get_rank() == 0):
            model.eval()
            moe_path = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/pretrain_{lm_config.hidden_size}{moe_path}.pth'

            # DDP 下需要取 module
            # 判断当前的model是都是一个DDP实例，DistributedDataParallel是一个pytorch用于跨多张GPU或者多进程同步训练的包装器
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                # 从DDP实例中取到真实model，再获取权重参数
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()

            # 半精度存储，节约磁盘空间
            state_dict = {k: v.half() for k, v in state_dict.items()}
            torch.save(state_dict, ckp)
            model.train()

####四、主函数入口 启动示例（双卡）： torchrun –nporc_per_node 2 1-pretrain.py

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MicroCortex Pretraining")
    parser.add_argument("--out_dir", type=str, default="../out")  # 输出文件位置
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="MicroCortex-Pretrain")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--accumulation_steps", type=int, default=8)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--warmup_iters", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=100)
    parser.add_argument('--local_rank', type=int, default=-1)
    parser.add_argument('--hidden_size', default=512, type=int)
    parser.add_argument('--num_hidden_layers', default=8, type=int)
    parser.add_argument('--max_seq_len', default=512, type=int)
    parser.add_argument('--use_moe', default=False, type=bool)
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_hq.jsonl")
    args = parser.parse_args()

    ####################
    # 模型配置
    ####################
    lm_config = MicroCortexConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                                  use_moe=args.use_moe)
    # 创建输出目录
    args.save_dir = os.path.join(args.out_dir)
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    # 每 step 处理多少 token (用于日志)
    tokens_per_iter = args.batch_size * args.max_seq_len
    device_type = "cuda" if "cuda" in args.device else "cpu"

    # wandb run 名称 = 超参组合
    args.wandb_run_name = f"MicroCortex-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"

    # AMP自动混合精度的上下文：CPU 下为 ctx为空，gpu下ctx为amp上下文管理器，其实就是打开了自动混合精度的一个开关
    ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast()

    # 判断是否为 ddp 进程（RANK 环境变量由 torchrun 注入）
    # 从环境变量中尝试读取RANK，如果不存在，就为-1，判断这个值是否等于-1，是就代表启动了ddp，不是就代表没有启动
    ddp = int(os.environ.get("RANK", -1)) != -1
    # 当前进程再本机上的GPU序号初始化为0
    # 没有启动ddp的情况下，这两个值不会被复写，如果启动，后面可能被复写
    ddp_local_rank, DEVICE = 0, "cuda:0"

    ####################
    # 随机种子
    ####################
    base_seed = 1337
    torch.manual_seed(base_seed)
    torch.cuda.manual_seed(base_seed)

    # 若为 DDP，需要调用初始化并根据 rank 调整种子/设备
    if ddp:
        # 初始化ddp_local_rank和DEVICE
        init_distributed_mode()
        args.device = torch.device(DEVICE)
        rank = dist.get_rank()
        torch.manual_seed(base_seed + rank)
        # 同时设置 CUDA 的随机种子
        torch.cuda.manual_seed(base_seed + rank)

    ####################
    # wandb初始化
    ####################
    if args.use_wandb and (not ddp or ddp_local_rank == 0):
        import wandb

        # 初始化wandb的项目和训练名
        wandb.init(project=args.wandb_project, name=args.wandb_run_name)
    else:
        wandb = None

    ####################
    # 模型、数据集初始化
    ####################
    model, tokenizer = init_model(lm_config)

    ####################
    # 模型参数检查
    ####################
    # for n, p in model.named_parameters():  # 遍历模型的所有可学习参数
    #     print(
    #         f"{n:60s} "  # ① 参数的名字，左对齐占 60 列
    #         f"{p.numel() / 1e6:.3f}M "  # ② 元素个数 ÷ 1e6 → 多少 “百万”，保留 3 位小数
    #         f"{tuple(p.shape)}"  # ③ 这块权重的形状，如 (512, 512)
    #     )

    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # 若开启了ddp，使用 DistributedSampler 保证各进程拿到不同切片
    train_sampler = DistributedSampler(train_ds) if ddp else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        pin_memory=True,
        drop_last=False,
        shuffle=False,  # DDP+Sampler 时 shuffle 放在 Sampler 内部，所以这里就不用shuffle了
        num_workers=args.num_workers,
        sampler=train_sampler
    )

    # AMP 梯度缩放器
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype in ['float16', 'bfloat16']))
    # AdamW 优化器
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    # 若启用 DDP，包裹模型；排除不需要同步的 pos_cis（静态预计算矩阵），但是其实原作者这里有错误，它的旋转矩阵变量注册名并不是pos_cis
    if ddp:
        params_to_ignore = set()

        # 添加所有 rotary embedding 相关的 buffer
        for name, module in model.named_modules():
            if isinstance(module, MicroCortexRotaryEmbedding):
                # 添加这个模块下的所有 buffer
                for buffer_name in module._buffers:
                    if buffer_name in ["inv_freq", "cos_cached", "sin_cached "]:
                        params_to_ignore.add(f"{name}.{buffer_name}")
        # ddp参数同步要忽略以上这些buffer
        model._ddp_params_and_buffers_to_ignore = params_to_ignore
        # todo:上面这里其实也是没有必要的，因为DDP 只会对 module.parameters(requires_grad=True) 做梯度 all-reduce；register_buffer 注册的张量默认 requires_grad=False，它们既不会产生梯度，也不会被梯度同步。
        # 注释掉再试试吧

        # 将分布式模型参数进行同步
        model = DistributedDataParallel(model, device_ids=[ddp_local_rank], find_unused_parameters=True)

    # 每 epoch 的 step 数1
    iter_per_epoch = len(train_loader)

    ####################
    # 开始训练
    ####################
    for epoch in range(args.epochs):
        train_epoch(epoch, wandb)

