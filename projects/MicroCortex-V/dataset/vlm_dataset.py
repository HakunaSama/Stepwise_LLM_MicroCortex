import json
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
from model.model_microcortex_v import MicroCortexVLM
import os

#关闭hugging face tokenizers库的多线程并行处理
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class VLMDataset(Dataset):
    def __init__(self, jsonl_path, images_path, tokenizer, preprocess=None, max_length=512,
                 image_special_token='@' * 196):

        super().__init__()
        # 加载文本数据
        self.samples = self.load_data(jsonl_path)
        self.images_path = images_path

        self.tokenizer = tokenizer
        self.max_length = max_length
        # 图像预处理器
        self.preprocess = preprocess
        # 文本中的图像占位符号，就是196个@
        self.image_token = image_special_token
        self.bos_id = tokenizer('<|im_start|>assistant', add_special_tokens=False).input_ids# 开始符的id
        self.eos_id = tokenizer('<|im_end|>', add_special_tokens=False).input_ids# 结束符的id

    def __len__(self):
        return len(self.samples)

    # 加载数据
    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                '''
                line：
                {
                "conversations": 
                    [
                        {"role": "user", "content": "提供给定图像的简要描述。\n<image>"}, 
                        {"role": "assistant", "content": "橄榄油是自由使用的健康成分。"}
                    ], 
                    "image": "GCC_train_002582585.jpg"
                }
                '''
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def _create_chat_prompt(self, conversations):
        '''
        构建符合ChatML格式的对话，conversations为字典列表
        [
            {"role": "user", "content": "提供给定图像的简要描述。\n<image>"},
            {"role": "assistant", "content": "橄榄油是自由使用的健康成分。"}
        ]
        '''
        messages = []
        for i, turn in enumerate(conversations):
            # user和assistant一对一轮，偶数是user，奇数是assistant
            role = 'user' if i % 2 == 0 else 'assistant'
            messages.append({"role": role, "content": turn['content'].replace('<image>', self.image_token)})
            # 对于我们自己的数据集，处理前后并没有区别，主要是为了应对role缺失或者和我们想要的标签不同的情况

        # 返回的是str，因为tokenize=False
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )

    '''
    生成和input_ids等长的loss_mask：位于<bos_id> … <eos_id>包围的区间置为1，其他token置为0
    也就是说，loss_mask把训练数据中除了模型回答的内容外全部置为0了，只有模型回答的内容被计算loss
    '''
    def _generate_loss_mask(self, input_ids):
        # 先初始化一个和input_ids长度相同的loss mask
        loss_mask = [0] * len(input_ids)
        i = 0
        # 逐个token遍历
        while i < len(input_ids):
            # 判断当前位置是否是起始标记，因为起始标记'<|im_start|>assistant'是多个token，所以需要切片比较
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                # 从起始位置继续往后遍历，直到找到结束标记，end就是结束位置了
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break
                    end += 1
                # 将loss mask的start到min(end和max_length)位置设置为1（可能没有end，那就取max_length）
                for j in range(start + 1, min(end + len(self.eos_id) + 1, self.max_length)):
                    loss_mask[j] = 1
                # 如果end没有到
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return loss_mask

    def __getitem__(self, index: int):
        '''
        sample为字典，内容如下：
        {
            "conversations":
                [
                    {"role": "user", "content": "提供给定图像的简要描述。\n<image>"},
                    {"role": "assistant", "content": "橄榄油是自由使用的健康成分。"}
                ],
            "image": "GCC_train_002582585.jpg"
        }
        '''
        # 获取一个样本
        sample = self.samples[index]
        # image_paths GCC_train_002582585.jpg
        image_paths = sample['image']
        # 构建该样本conversations列表的对话类型的str
        prompt = self._create_chat_prompt(sample['conversations'])
        # 获取tokenizer之后的输入
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        # 对不够长度的进行padding
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        # 生成损失掩码
        loss_mask = self._generate_loss_mask(input_ids)

        # 构建训练数据
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)
        # 到此位置对于conversations中内容的处理和LLM的SFT数据集中的处理完全相同
        # 但是下面要开始不同了，要开始处理image的部分了

        image_tensors = []
        # 遍历samples中所有的image
        for image_name in image_paths.split(','):
            # 将image_name字符串首尾处的空白字符（包括空格、制表符 \t、换行符 \n 等）都去掉
            image_name = image_name.strip()
            # 打开图片
            image = Image.open(f'{self.images_path}/{image_name}')
            # 使用MicroCortex中的图像编码器进行编码
            image_tensor = MicroCortexVLM.image2tensor(image, self.preprocess)
            image_tensors.append(image_tensor)

        # torch.stack是在新维度上堆叠，比如[1,2,3][4,5,6]变成[[1,2,3],[4,5,6]]
        image_tensors = torch.stack(image_tensors, dim=0)

        # 到这里我们就获得了文本数据X，标签Y，损失掩码用于控制哪些部分计算损失，图像的张量用于替换X中的占位符
        return X, Y, loss_mask, image_tensors
