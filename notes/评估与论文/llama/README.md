## Llama1：open and efficient foundation language models——开放高效的基础语言模型

![image-20250703225010400](./assets/image-20250703225010400.png)

使用完全公开渠道可以获取的数据，性能表现媲美gpt3

![image-20250703225104004](./assets/image-20250703225104004.png)

之前的scaling law计算都是根据计算代价来评估的，比如左边图有两个模型的训练loss曲线，黄色的是10B的模型，红色的是50B的模型，随着训练时间增加，也就是计算花费不断增加，两个模型的loss都不断降低，刚开始小模型的loss下降的快，但是随着训练的进行，小模型的性能逐渐饱和，下降逐渐变慢，大模型下降的速度超过了小模型，当我们设定一个期望损失时，可以看到大模型的训练花费代价小于小模型。之前scaling law都是以训练花费来评估的，所以会认为在到达我们指定的这个模型性能时，训练大模型更加划算，

但是meta不这么认为，他认为比起训练计算代价而言，更应该看重推理时的计算代价，因为训练只有一次，但是推理确实无数次的，按照之前的scaling law的经验，对于10B的模型，建议用2000亿个token进行训练，但是meta发现7B的模型即使使用了一万亿的token，性能还是可以一直增长，这就是meta认为的efficient，meta在llama系列中一直都认为增加训练数据比扩大模型参数更有效，

**llama1训练使用的数据：**

![image-20250703225814825](./assets/image-20250703225814825.png)

llama1全部采用了公开渠道可以获取到的数据，对CommonCrawl，llama1用2017到2020年的数据，并且进行了去重和去掉了非英文数据；用线性模型对文本质量进行分类，这个线性模型将wikipedia引用的网页作为正例，其他网页作为负例来训练；来自书和维基百科的文本训练用了两个epoch，其他文本只用了一个epoch；总共1.4T个token；训练时的上下文长度为2048，用了2048个A100 80G的gpu，用时21天。

## 模型架构设计

llama1的模型架构和gpt一样采用了transformer的decoder only的结构并做了以下修改：

1.和gpt3一样将Normalization从每个子层的输出位置移动到了输入位置，提高训练稳定性；

2.将LayerNorm改成RMSNorm，减少计算开销

3.采用旋转位置编码，

4.采用silu激活函数，提升模型表达能力

**RMSNorm：是在LayerNorm的基础上做了改进：**
$$
LayerNorm=\frac{x-E[x]}{\sqrt{Var[x]+\epsilon}} * \gamma+\beta \quad\quad RMSNorm=\frac{x}{\sqrt{Mean(x^2)-\epsilon}}*\gamma
$$
动机是进行Normalization的时候，对特征进行平移并不能改变特征的分布，所以可以去掉平移相关的部分，一个是LayerNorm对输入特征减去均值的部分$x-E[x]$，另一个是对标准化后进行线性变化时的偏差参数$\beta$，所以RMSNorm的公式就是x除以根号下x平方的均值，然后乘以一个可学习的参数$\gamma$，在分母这里还有一个放出除以0的小的$\epsilon$，代码实现如下：

```python
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        # 定了可学习的参数weight，也就是公式中的gamma
        self.weight=nn.Parameter(torch.ones(hidden_size))
        # 定义防止除以0的epsilon
        self.variance_epsilon=eps
        
    def forward(self,hidden_states):
        input_dtype=hidden_states.dtype
        hidden_states=hidden_states.to(torch.float32)
        # 对特征平方这里叫作方差求均值
        variance=hidden_states.pow(2).mean(-1,keepdim=True)
        # 特征乘以方差的倒数平方根
        hidden_states=hidden_states*torch.rsqrt(variance+self.variance_epsilon)
        # 返回时乘以gamma
        return self.weight*hidden_states.to(input_dtype)
```

**silu激活函数：**
$$
silu=x*sigmod(x)=\frac{x}{1+e^{-x}}
$$
公式是x*sigmod(x)，可以看到在0值附近时，它的图形更加光滑，在远离0值时，函数曲线和relu很相似，

![image-20250703232207803](./assets/image-20250703232207803.png)

经过实验发现，silu激活函数一般可以提升模型精度，但是因为和relu相比，它要计算指数函数，所以计算代价较高，

## llama2：Open foundation and fine-tuned chat models

![image-20250703232617917](./assets/image-20250703232617917.png)

llama2有三个值得注意的点：更加open，可以商用；训练数据更大，贯彻了meta的增加数据量比增加模型参数更有效的观念；通过微调训练了chat model对标chat gpt。

![image-20250703232802205](./assets/image-20250703232802205.png)

llama2的训练数据比llama1多了40%，达到了2T的token，训练时的上下文从2048翻倍到了4096，一共放出了3个不同大小的版本，7B、13B和70B，监督微调用了10万条数据，其中70B的模型用了172万gpu小时，相当于2048个gpu训练35天。

**llama2的训练流程：**

![image-20250703233120578](./assets/image-20250703233120578.png)

首先在处理好的无标注数据上进行自回归预训练，然后进行监督微调训练，接下来通过人类偏好数据训练两个模型，一个是安全奖励模型，一个是有用奖励模型，然后用强化学习对模型训练，最终得到了llama2的chat模型，我们这里有强化学习的专门章节，需要的自行学习。

![image-20250703233359359](./assets/image-20250703233359359.png)

即使用了2万亿的token进行训练，不同大小的模型都还有进一步提升的空间，数据量看来还可以更大，后面在训练llama3的时候，meta也确实这么做了。

llama在模型架构中引入了GQA，这一部分内容我们有专门章节讲解，需要的请自行学习。

## llama3：

llama3已经放出了8B和70B的模型，

**llama3的模型架构：**

它的字典大小从32000token扩充了4倍，达到了12万8千token，大大提高了推理效率，比如原来一个中文被编码为多个token，现在只需要被编码为1个token，原来需要多次推理才能输出一个汉字，现在只需要推理一次就可以输出一个汉字，因为字典的增大，embedding层和分类头增加，所以最小的模型参数也从7B变成了8B；

llama2只有70B模型采用了GQA，但是llama3所有的模型包括8B模型，都采用了GQA机制；

训练时序列长度从4096扩充到了8192；

训练数据部分采用了恐怖的15T token的数据，全部来自公开数据，数据量是llama2的七倍，训练数据中的代码量增加了4倍，有研究证明，代码数据是可以提高模型的逻辑推理能力的；

另外训练数据里有5%高质量的非英文数据，涵盖了30多种语言；

同样对所有数据进行了清洗，而且让llama2生成的数据来帮助训练文本质量分类器，注意这里训练的是数据清洗阶段的文本质量分类器，并不是让llama2生成的数据直接来训练llama3；

在微调阶段，除了开源的数据集外，还人工标注了1000万样本。

![image-20250703234115427](./assets/image-20250703234115427.png)

**在训练技能方面：**

定制了一系列的缩放定律，通过小模型的表现可以在大模型训练前预测大模型的表现，在GPT的学习中说过，这时gpt的独家秘籍；

meta还是强调增加数据量比增加模型参数更加有效，8B的模型即使使用15万亿的token进行训练，性能还是没有饱和；

llama3在两个定制的2万4千和gpu组成的集群上进行训练的，而且是h100gpu，有效训练时间超过了95%，比llama2提高了3倍。

![image-20250703234541615](./assets/image-20250703234541615.png)

**指令微调：**

llama2的时候微调后的模型叫做llama2-chat，现在叫做llama3-instruct，可以看出现在大模型不仅用在聊天上，更多是做指令跟随，在智能应用里完成各种任务，llama3的指令微调用到了sft、拒绝采样、ppo、dpo这些技术，这些技术在我们的项目中均有对应章节，有需要的请自行学习对应章节。