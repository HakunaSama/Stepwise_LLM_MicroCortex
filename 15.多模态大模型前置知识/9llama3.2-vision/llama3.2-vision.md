# llama3.2-vision

![image-20250728143711927](./assets/image-20250728143711927.png)

以这张图片为例，llama3.2 11b多模态模型给出的描述为

这张图片是一个橙色猫带着狮子头饰，站在树上，猫的毛色是橙色和白色，头上戴着狮子头饰，猫的前爪和前脚都在树枝上，树枝上有绿叶，背景是白色的天空

可见模型的效果还是非常不错的，

## llama vision对图片的预处理

以699*852的图片为例，llama的视觉编码器定义了一个tile，也就是一个块的大小为560\*560，一个图片最多可以占4个tile，根据不同的长宽比，tile之间可以有以下不同的组合方式，对应不同的图像分辨率，在这8个不同的tile组合方式中，找到最适合处理图片的分辨率

![image-20250728144335021](./assets/image-20250728144335021.png)

适配的原则是，对图片进行不改变宽高比的缩放，完全放入其中一个里，缩放最小的就是最佳的tile组合方式，缩放的原则是只对图片进行缩小，不进行放大，这样对于示例图片最终适配到1120*1120的分辨率下了，tile里除了图片剩余部分就用0进行padding，

为了处理的一致性，最终得到图片的像素值都为4\*3\*560\*560，4个块，3个通道，同一个图片不同的尺寸下适配到的tile的组合方式也是不一样的，

![image-20250728144551755](./assets/image-20250728144551755.png)

llama vision模型里通过mask标志图片占了几个块，比如1111代表占了4个块，1100代表占了左边两个块，1000代表占了左上角一个块，

![image-20250728160751062](./assets/image-20250728160751062.png)

接下来向我们之前介绍vit模型里一样，经过预处理的图片，每一个560\*560的tile都被会划分为40*40一共1600个patch，每个patch的像素大小为14\*14，每个patch中的像素总数3\*14\*14展平后通过线性层映射到1280维度的特征，也就是vit中的hidden size，接下来调整维度为4\*1600\*1280，4代表4个tile，1600代表一个tile里40\*40个patch进行展平，1280是每个patch里embedding的维度，

然后给图片加上tile位置编码，4个tile一共有8种不同的组合方式，对应8个不同的可学习的位置编码，这里加上tile位置编码的作用是让模型可以学到不同tile之间的位置关系，

然后再给每个tile分别增加一个分类token，tensor的形状变成4\*1601\*1280，然后给每个tile内部不同的patch增加位置编码，patch位置编码一共有1601个长度为1280的可学习参数

然后将4个tile所有的patch一字排开，成为一个6404\*1280的张量，

输入视觉编码器模块，这里不同于llava，llama vision模型中不同的tile patch之间是可以看到对方的，首先经过32个视觉编码器模块，输出的张量形状不变，再加上一次tail位置编码，

然后在进入8层视觉编码器，后边的8层视觉编码器采用了之前讲过的tanh gating的门控子注意力和前馈网络模块，

在vit模型中，vit前面的层关注的局部特征多一些，后面的层关注的全局特征多一些，llama vision也希望后面8层多提取全局特征，所以后面8层叫做global transformer，然后global transformer最后一层的输出作为全局特征，合并前面3、7、15、23、30层的局部特征，一共是4\*1601\*7680，最终视觉编码输出的特征为4\*1601\*7680，其中4为tile数量，1601为每个tile里patch的数量，7680为每个tile里的特征维度，这7680个特征里既包含网络最终层提取的图片全局特征，也包含前面曾提取的图片细节特征，

![image-20250728161656642](./assets/image-20250728161656642.png)

llama在原模型的输入字典里引入了特殊token：\<|image|\>，来表示输入序列中的图片，比如下面这段对话，首先是文字“给你看一张图片”，接着输入一张图片，然后又输入文字“用中文描述你看到的图片”，在transformer库里，定义一个message，其中文本的类型为text，图片的类型为image，messages并不需要传入实际的图片，实际的图片会经过处理直接传入给多模态大模型的图片编码器，这里生成的是传入给语言模型的文本序列token，可以看到文本token序列里image token作为图片的占位符存在，

![image-20250728161821960](./assets/image-20250728161821960.png)

## 多模态转化部分

llama采用了最简单的方式进行视觉模态的转化，只用了一层线性层进行转换，将维度为7680的视觉特征转换为语言模型中的4096的特征维度，然后将4个tile的patch拉平，转化为6404个token，每个token的特征长度为4096

语言模型的部分采用的是预训练好的llama3.1的语言模型，输入为处理好的文本token，里面有图片的占位符，然后经过预训练的llama3.1的decoder层，在训练过程中这一部分参数始终保持冻结，不参与训练，在冻结的decoder层之间插入一些可训练的cross attention层，cross attention的query来自上一层的输出，kv来自视觉编码器的输出，在这里进行多模态的融合，然后是前向传播，需要注意的是这里也加了tanh，为的是在开始训练时，不影响原始语言模型的能力，对于llama11b多模态模型是在3、8、13、18、23、28、33、38层增加了多模态融合的cross attention层，

最后通过llm head输出生成的回答，这就是llama vision模型的结构，

![image-20250728162553293](./assets/image-20250728162553293.png)

## 如何在transformer库中调用llama多模态模型

```python
from transformers import BitsAndBytesConfig
import torch
from PIL import Image
from transformers import MllamaForConditionalGeneration,AutoProcessor
model_path=r'D:\work\models\Llama-3.2-11B-Vision-Instruct'

## 首先是定义量化加载配置
bnb_config=BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_conmpute_dtype=torch.bfloat16
)

## 然后加载模型，注意这里的模型类型是MllamaForConditionalGeneration
model=MllamaForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    quantization_config=bnb_config,
    device_map="auto"
)

## 然后加载processor，这里就包含了图片的预处理器和tokenizer
processor=AutoProcessor.from_pretrained(model_path)
## 读入图片
img=Image.open(r"D:\work\cat.jpg")
## 定义输出的文本，注意需要在文本中预留图片的位置
messages=[{"role":"user","content":[
    			{"type":"image"},
    			{"type":"text","text":"用中文描述你看到的图片"}
				]
          }]
## 格式化输入文本
input_text=processor.apply_chat_template(messages,add_generation_prompt=True)
## 将读入的图片和格式化后的文本，通过processor处理成多模态大模型的输入
inputs=processor(
    img,
    input_text,
    add_special_tokens=False,
    return_tensors="pt"
).to(model.device)
## 得到输出
output=model.generate(**inputs,max_new_tokens=200,do_sample=False)
## 通过processor将输出的文本token进行解码，输出文本
print(processor.decode(output[0]))
```

llama3.2vision模型也是可以处理多张图片的，你只要在输入文本中插入多个image占位符，读入多个图片，将他们放入一个数组里进行处理就可以了

```python
## 在输入文本中插入多个img占位符
messages=
[{"role":"user","content":[
    			{"type":"text","text":"图片1：\n"},
    			{"type":"image"},
    			{"type":"text","text":"图片2：\n"},
    			{"type":"image"},
    			{"type":"text","text":"\n简短说出两张图片里有什么"}
				]
          }]

##<|begin_of_text|><|start_header_id|>user<|end_header_id|>
图片1：
<|image|>
图片2：
<|image|>
简短说出两张图片里有什么
<|eot_id|><|start_header_id|>assistant<|end_header_id|>

## 读入多个图片，将他们放入一个数组里进行处理
img1=Image.open(r"D:\work\cat.jpg")
img2=Image.open(r"D:\work\dog.jpg")
images=[img1,img2]
inputs=processor(
    images,
    input_text,
    add_special_tokens=False,
    return_tensors="pt"
).to(model.device)

output=model.generate(**inputs,max_new_tokens=200,do_sample=False)
print(processor.decode(output[0]))
```

llama模型内部会通过mask机制，让每个文本token只看到自己前面的那个图片，这个flamingo的处理方式是类似的，我们之前在讲flamingo模型时也说过，实际上由于子注意力，每个token都可以间接看到前面所有的图片，需要注意的是如果两张图片中没有文本token，那么两张图片后的token就可以同时看到多张图片了，