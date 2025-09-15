import os

import torch
import warnings
from .model_microcortex import *
from typing import Optional, Tuple, List
from torch import nn
from transformers import CLIPProcessor, CLIPModel
from typing import List

warnings.filterwarnings('ignore')

class VLMConfig(MicroCortexConfig):
    model_type = "microcortex-v"

    def __init__(
            self,
            # 图像占位符，因为我们使用的图像编码器输出14*14=196个token
            # 如果要使用其他图像编码器，或者使用分块更多的ViT，这里就要增加占位符
            image_special_token: str = '@' * 196, # 这个其实我们用不到，@进行tokenizer之后就是34，这里只是为了告诉你34是什么含义
            image_ids: List = [34] * 196,
            **kwargs,
    ):
        self.image_special_token = image_special_token
        self.image_ids = image_ids
        super().__init__(**kwargs)

# 定义一个视觉特征线性变换层，用来将图像编码器的输出转到我们的LLM相应维度，然后才能够和文本token一起使用
# 图片embedding之后的维度是768
class VisionProj(nn.Module):
    def __init__(self, ve_hidden_size=768, hidden_size=512):
        super().__init__()
        self.ve_hidden_size = ve_hidden_size
        self.hidden_size = hidden_size
        self.vision_proj = nn.Sequential(
            nn.Linear(self.ve_hidden_size, self.hidden_size)
        )

    def forward(self, image_encoders):
        vision_proj = self.vision_proj(image_encoders)
        return vision_proj


# 定义多模态大模型架构，继承自语言模型MicroCortex
class MicroCortexVLM(MicroCortexForCausalLM):
    config_class = VLMConfig

    def __init__(self,
                 params: VLMConfig = None,
                 vision_model_path="./model/vision_model/clip-vit-base-patch16"):# clip模型路径
        super().__init__(params)
        if not params: params = VLMConfig()
        self.params = params

        # 获取预训练的图像编码器vision_encoder和图像预处理processor
        self.vision_encoder, self.processor = self.__class__.get_vision_model(vision_model_path)
        self.vision_proj = VisionProj(hidden_size=params.hidden_size)

    # 静态函数，加载视觉编码器
    @staticmethod
    def get_vision_model(model_path: str):
        from transformers import logging as hf_logging
        hf_logging.set_verbosity_error()# 设置transformers日志级别为错误，减少输出
        if not os.path.exists(model_path):
            return None, None
        # 获取CLIP预训练模型和图像预处理器
        model = CLIPModel.from_pretrained(model_path)
        processor = CLIPProcessor.from_pretrained(model_path)
        # 冻结 vision_encoder 的所有参数
        for param in model.parameters():
            param.requires_grad = False
        return model.eval(), processor

    # 将图片进行预处理，将图片转成tensor格式
    @staticmethod
    def image2tensor(image, processor):
        # 先转成RGB格式
        if image.mode in ['RGBA', 'LA']: image = image.convert('RGB')
        # 使用clip图片处理器预处理图片
        # 包括resize、normalize、cnn、转成tensor
        inputs = processor(images=image, return_tensors="pt")['pixel_values']
        return inputs # inputs[1, 3, 224, 224]

    # 获取图像tensor的embedding
    @staticmethod
    def get_image_embeddings(image_tensors, # 预处理后的图像tensor
                             vision_model): # clip视觉模型
        with torch.no_grad():
            outputs = vision_model.vision_model(pixel_values=image_tensors)
        # 去掉第一个分类头token，img_embedding[batch_size, seq_len-1, hidden_size]
        # [batch_size, 197, hidden_size] -> [batch_size, 196, hidden_size]
        # squeeze()去掉维度为1的维度,如果batch_size为1,img_embedding[seq_len-1, hidden_size]
        img_embedding = outputs.last_hidden_state[:, 1:, :].squeeze()
        # img_embedding [batch_size, seq_len, hidden_size],其中seq_len为197=14*14+1,因为第一个token是分类头
        return img_embedding

    """
    将图像embedding插入到语言模型的占位符中
    Args:
        tokens:         输入token_ids序列[batch_size, seq_len]
        h:              语言模型的隐藏状态[batch_size, seq_len, hidden_size]
        vision_tensors: [batch_size, num_images, ve_hidden_size]
        seqlen:         最大序列长度，防止超长截断
    Raise:
        h: 修改后的
    """
    def count_vision_proj(self, tokens, h, vision_tensors=None, seqlen=512):
        def find_indices(tokens, # token_id序列 [batch_size, seq_len]
                         image_ids): # 图像占位符的token ID列表，也就是196个34
            '''
            找到tokens序列中所有连续匹配image_ids的子序列索引位置,用来定位每个image token在batch中的位置
            '''
            image_ids_tensor = torch.tensor(image_ids).to(tokens.device)
            len_image_ids = len(image_ids)
            # 如果图像占位符长度超过序列长度，说明图片放不进去，直接返回
            if len_image_ids > tokens.size(1):
                return None

            # 使用unfold创建滑动窗口，查找连续匹配的子序列
            tokens_view = tokens.unfold(1, len_image_ids, 1)
            # 检查每个位置是否和image_ids完全匹配，matches: [batch_size, seq_len-len_image_ids+1] 布尔类型
            matches = (tokens_view == image_ids_tensor).all(dim=2)

            # 为每个batch创建匹配位置的字典
            return {
                batch_idx: [(idx.item(), idx.item() + len_image_ids - 1) for idx in
                            matches[batch_idx].nonzero(as_tuple=True)[0]]
                for batch_idx in range(tokens.size(0)) if matches[batch_idx].any()
            } or None

        image_indices = find_indices(tokens, self.params.image_ids)
        if vision_tensors is not None and image_indices:
            vision_proj = self.vision_proj(vision_tensors)
            if len(vision_proj.shape) == 3:
                vision_proj = vision_proj.unsqueeze(0)
            new_h = []
            for i in range(h.size(0)):
                if i in image_indices:
                    h_i = h[i]
                    img_idx = 0
                    for start_idx, end_idx in image_indices[i]:
                        if img_idx < vision_proj.size(1):
                            h_i = torch.cat((h_i[:start_idx], vision_proj[i][img_idx], h_i[end_idx + 1:]), dim=0)[
                                  :seqlen]
                            img_idx += 1
                    new_h.append(h_i)
                else:
                    new_h.append(h[i])
            return torch.stack(new_h, dim=0)
        return h

    def forward(self,
                input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None,
                past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
                use_cache: bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                pixel_values: Optional[torch.FloatTensor] = None,
                **args):
        batch_size, seq_length = input_ids.shape
        past_key_values = past_key_values or [None] * len(self.model.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

        hidden_states = self.model.dropout(self.model.embed_tokens(input_ids))

        if pixel_values is not None and start_pos == 0:
            if len(pixel_values.shape) == 6:
                pixel_values = pixel_values.squeeze(2)
            bs, num, c, im_h, im_w = pixel_values.shape
            stack_dim = 1 if bs > 1 else 0
            vision_tensors = torch.stack([
                MicroCortexVLM.get_image_embeddings(pixel_values[:, i, :, :, :], self.vision_encoder)
                for i in range(num)
            ], dim=stack_dim)
            hidden_states = self.count_vision_proj(tokens=input_ids, h=hidden_states, vision_tensors=vision_tensors,
                                                   seqlen=input_ids.shape[1])

        position_embeddings = (
            self.model.freqs_cos[start_pos:start_pos + seq_length],
            self.model.freqs_sin[start_pos:start_pos + seq_length]
        )

        presents = []
        for layer_idx, (layer, past_key_value) in enumerate(zip(self.model.layers, past_key_values)):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)

        hidden_states = self.model.norm(hidden_states)

        aux_loss = sum(
            layer.mlp.aux_loss
            for layer in self.model.layers
            if isinstance(layer.mlp, MicroCortexMOE)
        )
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        self.OUT.__setitem__('last_hidden_state', hidden_states)
        self.OUT.__setitem__('logits', logits)
        self.OUT.__setitem__('aux_loss', aux_loss)
        self.OUT.__setitem__('past_key_values', presents)
        return self.OUT