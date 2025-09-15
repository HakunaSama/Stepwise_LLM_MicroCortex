# VLLM内部原理

vLLM可以让我们的推理速度比直接调用模型的Genarate方法快24倍，这是怎么做到的呢？

首先我们需要了解一下KV cache的概念，如果你已经看过MicroCortex的代码，我们在MLA中使用的kvcache是用来存储compresskv和krope的，如果你对代码有疑惑正好进行一下深入理解。

我们来回顾一下大模型是如何生成的，我们输入”中国的历史“，它被分成3个token，然后生成下一个token”非常“，

![image-20250703203514832](./assets/image-20250703203514832.png)

然后”非常“被拼接到输入，用”中国的历史非常“来预测下一个token，得到”悠久“这个token，

![image-20250703203602719](./assets/image-20250703203602719.png)

我们再回顾一下transformer架构中的self attention机制，我们输入”中国“、”的“、”历史“这三个token，由于每一个token都只能和前面的token做注意力机制，第一个token”中国“只能和自己做注意力，输出是自己的v；对于第二个token”的“，它用自己的q向量查询”中国“这个token和自己这个token的k向量，得到注意力权重后，对”中国“这个token的v和自己的v进行加权求和，得到自己的输出，

![image-20250703203924396](./assets/image-20250703203924396.png)

对于”历史“这个token，它的q向量查询前两个和自己的k向量生成注意力权重，然后对前两个和自己的v向量进行加权求和，得到自己的输出，经过多层decoder得到下一个token”非常“

![image-20250703204057580](./assets/image-20250703204057580.png)

然后把”非常“这个token加入输入中，这时因为前三个token的每一层的kv向量都已经计算过了，而且它们的值不受新的token的影响，因为每个token只和自己前面的token做注意力计算，结果不受新的token的影响，所以没有必要再次计算，

![image-20250703204146018](./assets/image-20250703204146018.png)

huggingface框架的generate方法默认会保存前面生成token的k和v向量，这样就可以加快计算，因为新加入的向量只用到前面token的k和v向量，所以只用保存前面token的k和v向量即可，而且新加入的向量，也会保存自己每一层的k和v向量，这就是kvcache，正式因为有了kvcache，在你和大模型进行一次对话时，随着模型输出的不断变长，你没有感觉到速度明显变慢，因为每次它只计算当前这个token，前面向量的kv都已经被缓存了，

![image-20250703204643499](./assets/image-20250703204643499.png)

以13B的模型为例，在推理时，参数占用26G的显存约65%，kvcache占12G显存约30%，

但是kvcache实际的利用率只有20%-40%，大部分的kvcache的显存都被浪费了，这种浪费有三种原因：

1.因为在大模型生成时并不知道要生成多少个token，所以总是按照生成参数里设置的最大的token数来预分配kvcache，比如最大的token数为1000，但是模型可能只生成到第100个token的时候就输出了终止符结束了，那么预分配的那900个token的kvcache就被浪费了，

2.假如一个样本真的可以输出到1000个token，但是在它刚刚输出第一个token的时候，剩下的token都还没有用到，但是显存已经被预分配占用了，这时其他的请求也无法响应，而未被响应的请求有可能只需要输出10个token就结束了，本来可以和正在进行输出的样本并行处理，

3.显存之间的碎片，即使最大生成长度一致，但因为prompt的长度不同，每次预分配的kvcache的大小也不同，当一个请求生成完毕，释放缓存，但是下一个请求的prompt的长度大于释放的这个请求的prompt长度，所以无法放入被释放的缓存中，这种无法被使用的缓存就是碎片。

vLLM就是解决了这种kvcache里的浪费问题，可以用更大的batchsize来处理请求，从而提高了系统的吞吐量，

![image-20250703205443236](./assets/image-20250703205443236.png)

原始的系统中请求的batchsize为8，经过vLLM优化后，batch_size可以增加到40，原来系统每秒可以响应300个token，通过vLLM优化有可以输出900个token，那vLLM究竟做了哪些优化工作呢？

## Page Attention

第一个优化是配置attention，实际上类似于kvcache的问题，操作系统中也有遇到过，操作系统给每个应用分配内存，到底要不要给每个程序预分配内存呢？程序关闭后又怎么回收内存，内存碎片怎么处理，怎么最大化利用内存，

![image-20250703205813442](./assets/image-20250703205813442.png)

操作系统是通过利用虚拟内存和页管理技术来解决的，操作系统分配内存是按照最小单元——页来分配，每个页是4K，物理内存被划分为很多页，每个进程要用到的内存被映射到不同的页上，

配置attention把显存也划分为kv block，

![image-20250703210117866](./assets/image-20250703210117866.png)

显存按照kv block来管理kvcache，每个请求需要的kv cache被划分到显存不同的kv block里，比如每个kvblock里可以缓存4个token的kv向量，

![image-20250703210300650](./assets/image-20250703210300650.png)

对于”中国 的 历史 非常 悠久“这五个token就对应到两个block里，这两个block在物理现存中可以是不连续的，随着大模型的推理产生了新的token，

![image-20250703210422674](./assets/image-20250703210422674.png)

比如这里的”，“它会继续加在未被填满的block里，直到当前的block被占满

![image-20250703210510031](./assets/image-20250703210510031.png)

然后vLLM会再分配一个block

![image-20250703210549155](./assets/image-20250703210549155.png)

vLLM克服了预分配的问题，不会提前占用显存，并且是按块分配，这样就减少了内存碎片，因为都是按照4个token一个block进行分配，碎片最大也只有3个token的kvcache，

接下来了解一下什么是虚拟内存，虚拟内存就是每个请求都有一个逻辑kvcache，在逻辑kvcache中显存好像是连续的，

![image-20250703210759753](./assets/image-20250703210759753.png)

vLLM的框架会在后台维护一个逻辑kvcache到实际显卡显存上kvcache的映射表，在进行配置attention的计算时，它会自动找到物理显存上block的kv向量进行计算，

每个请求都有自己的逻辑kvcache，其中prompt和生成的新的token的kv向量，看起来好像都是放在连续的显存上，方便程序操作，

vLLM框架内部维护了映射表，在配置attention进行计算时，获取实际显卡上的kvblock中的kv向量，

![image-20250703211120589](./assets/image-20250703211120589.png)

比如这里看到物理显卡上显存里的kv block是比较混乱的，但是第一个请求”中国的历史非常悠久“和第二个请求”我喜欢学习数学和英语“，它们的逻辑kvcache里的显存看起来都是连续的，虚拟内存的作用就是让程序在使用内存时，感觉自己使用的是连续的内存，但实际操作系统分配时却并不是连续的，这都是通过中间的映射表来实现的，vLLM将这个思想应用到了kvcache上，

配置attention的优点：它使用block来分配内存，不用我们提前分配，用block来分配减少了碎片的大小，并且使用了逻辑kvcache方便了代码的实现和调用，最终将kvcache的利用率从原来的20%-40%提高到了现在的96%。

## Sharing KV Block

vLLM的第二个改进是进行了kv block的共享，当我们在利用大模型进行生成时，有时候会想用一个prompt生成多个不同的输出，比如我们想让大模型对一句中文生成多个不同的英文翻译：

prompt：请把下面这句话翻译成英文：{item}

在vLLM的sampling的参数里，你可以设置N为大于1的整数来实现这个功能，

![image-20250703211954468](./assets/image-20250703211954468.png)

此时同一个prompt会产生两个不同的序列，它们的prompt都是相同的：”请把下面这句话翻译成英文：色即是空“，这是两个序列，但是在显卡的显存里，只存放了一份prompt token的kv block，每个block都标记自己现在被两个序列引用着，只有当引用数为0的时候，这个block占用的显存才会被释放，

接着第一个序列开始生成，它生成的第一个token是”Color“，这时会触发copy on write机制，也就是它发现自己要继续写入的block的引用数不是1，而是2，表示这里被两个序列引用着，所以它不能直接写入，

![image-20250703212615672](./assets/image-20250703212615672.png)

必须自己拷贝一份来写入，拷贝一份后，在自己的拷贝上写入”Color“这个token的kvcache，原来那个block的引用数就减少为1了，自己新写入的这个拷贝引用数变为1，接着序列2生成自己的下一个token是”Matter“，它看到自己引用的block2引用数是1，可以直接写入，

![image-20250703212320515](./assets/image-20250703212320515.png)

于是写入自己的下一个token”Matter“

![image-20250703213013373](./assets/image-20250703213013373.png)

然后两个序列就各自往下生成，但是它们prompt的起始部分的kv block是共享的，这节省了显存，

kv block的共享还可以优化beam search里的显存占用，，比如这样一个beam search，beam是3，”中国的历史“这一部分被3个beam引用，”非常悠久“这一部分被2个beam引用，它们之间都共享这些token的kv cache，

![image-20250703213259849](./assets/image-20250703213259849.png)

这就是vLLM的改进，它通过配置attention和sharing kv block大大提升了大模型的推理性能，它的代码调用也非常简单：

```python
from vllm import LLM,SamplingParams
# 首先把所有的prompts放到一个数组中
prompts=[
	"Hello, my name is",
    "The president of the United Sates is",
    "The capital of France is",
    "The future of AI is",
]
# 设置sampling_params
sampling_params=SamplingParams(temperature=0.8, top_p=0.95, max_tokens=10)
# 定义大模型
llm=LLM(model="/mnt/d/work/model/Yi-1.5-6B-Chat")
# 通过传入prompts和采样参数调用大模型
outputs=llm.generate(prompts, sampling_params)

# 打印输出
for output in outputs:
    prompt=output.prompt
    generated_text=output.outputs[0].text
    print(f"Prompt:{prompt!r},Generated text:{generated_text!r}")
```

