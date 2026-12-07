# BLIP2 Bootstrapping language-image pre-training weith frozen image encoders and large language models通过冻结图像编码器和大语言模型进行语言-图像预训练的自举方法

从Albef到Blip1，再到Blip2，一作都是同一个人，Li Junnan，他在Albef论文中就强调，在多模态特征进行融合前，需要先对齐不同的模态，Align before Fuse，albef因此得名，并且在blip1中也是通过图像文本对比学习，image text constrast-itc，图像文本匹配任务，image text march-itm任务，来对图片和文本进行多模态的对齐和融合，

blip2论文的动机是不再从头训练一个全新的多模态大模型，而是利用已经训练好的视觉编码器和大语言模型来构造一个多模态大模型，因为从头训练对于一个普通研究者已经是不可能了，第二点是在训练多模态大模型的生成能力之前需要先对多模态特征进行对齐和融合，

所以blip2对应的方法就为：1.通过一个桥接模型连接冻结的视觉编码器和大语言模型，2.训练过程也应该分成两个步骤，第一个步骤是视觉语言的表示学习，这一步骤进行文本和视觉特征的对齐和融合，第二个步骤是基于图像的语言生成学习，这一步训练模型的多模态生成能力，

按照blip2的思想来看flamingo，就发现flamingo有两个缺点

![image-20250729234754864](./assets/image-20250729234754864.png)

1.不是一个存粹的桥接器，它的perceiver resampler是一个桥接器，连接视觉编码器和大语言模型，但是它还有嵌入到大语言模型内部的gated cross attention dense layer，这个就不够优雅，而且也导致flamingo增加和训练的参数量非常大，

2.flamingo直接用多模态生成任务来训练模型，没有事先做多模态的对齐和融合训练，

blip2比flamingo好多少呢？看一下对比实验

![image-20250729235216851](./assets/image-20250729235216851.png)

最大的blip2可训练参数只有108M，flamingo80B的可训练参数要10.2B，而且加上图像编码器和大语言模型的参数量，flamingo是80B，而blip2最大的只有12.1B，blip2在VQAv2的测试集上得分为65，而flamingo只有56.3，而在QK-VQA上的得分，flamingo的得分是高于blip2的，这是因为在这个测试集上它更注重考查一些外部知识，这个更主要是在考察大语言模型的能力，而flamingo采用的大模型的参数量要大得多，所以占优势，

以blip1为例，多模态常见的任务有图像文本对比学习的itc任务，有图像文本匹配的itm任务，有基于图像的文本生成任务，

![image-20250729235646560](./assets/image-20250729235646560.png)

blip2也同样采用了这些训练任务，

## blip2的网络结构

![image-20250729235824636](./assets/image-20250729235824636.png)

由两部分构成：一部分是图像transformer模块，另一部分是文本transformer模块，他们的self attention和feed forward层都是从预训练的bert直接初始化的，image transformer的cross attention是随机初始化的，而且这两个模块共享self attention层，后面我们会说为什么要共享self attention层，

image transformer的输入是32个，维度为768的可学习的embedding，它通过cross attention，从图像编码器获取图像信息，query来自32个query token，而kv来自图像编码器，最终输出32个维度为768的视觉特征，

text transformer这里没什么特别，就是一个标准的bert结构

## 第一阶段，视觉语言表示学习

![image-20250730001857788](./assets/image-20250730001857788.png)

其中第一个任务就是itc任务，训练数据是图片文本对数据，图片经过图像编码器转化为图像特征，image transformer经过cross attention将图像特征转换为32个768维的加工后的图像特征，文本侧在最前面加上一个可学习的cls token，取最后一层cls token的输出作为文本的表示，image transformer这边的输出有32个，每个都和文本这边的输出计算相似度，以最大的相似度作为图片文本对的相似度，itc任务image这边的32个query token和text这边的文本token都是各自进行自己的self attention，blip在训练时因为要训练的参数很少，所以batch size可以做到很大，做到了2320，所以取消了在blip中使用的动量模型，

![image-20250730002411191](./assets/image-20250730002411191.png)

第二个任务，itm任务也就是图片文本匹配的二分类任务，图片文本匹配任务是需要同时融合图片和文本两个模态的特征的，所以这时在image transformer这边的32个query token在做self attention时，是可以看到text transformer的text token的，同样text token在做自注意力时也是可以看到image这边的query token的，所以Q和T之间都是可以互相看到的，这也是为什么它们要共享self attention的原因，image这边有32个token，怎么做图像文本匹配的二分类呢？对32个输出都做2分类，每个得到一个logit，然后把32个logit进行平均，就得到了最后ITM二分类的最终logit

![image-20250730002843467](./assets/image-20250730002843467.png)

第三个任务，ITG任务，也就是基于图片的文本生成，因为是基于图片的文本生成，文本这边需要能看到图片的token，而且因为是文本生成模型，文本也只能看到自己前面的token，所以可以看到图片的query token Q只能看到Q不能看到text token T，而text token T可以看到自己前面的query token Q和自己前面的text token，同时在生成任务时，会在文本前面加一个dectoken来表示生成任务，因为text transformer没有直接从image encoder获取信息，它要通过image transformer来间接获取图片信息，所以这就迫使image transformer这32个token要学到好的图像表征，

最后看一下 总览图

![image-20250730003317106](./assets/image-20250730003317106.png)

ITM任务，Q和T在做self attention时是可以互相看到对方的，

在基于图像的文本生成任务时，Q可以看到自己，T可以看到所有的Q以及自己前面的T，

在做图像文本对比学习任务时，Q只能看到Q，T只能看到T，

## 第二阶段：基于图像的语言生成

![image-20250730003637224](./assets/image-20250730003637224.png)

第二阶段只用到image transformer，它将图像encoder的特征转化32个维度为768的图像特征，然后经过一个线性投射层，投射到大语言模型需要的embedding的维度，转换为32个包含图像信息的token输入大模型。

blip2实验了两种不同实现的大语言模型，一种是只有decoder的，一种是encoder和decoder的，在encoder和decoder的模型架构下，把图像token和上文一起送入encoder，然后让decoder生成下文，

## 训练细节

训练数据和训练blip1是一样的，并且用blip1进行了数据的生成和过滤操作，

图像编码器采用了vit，而且删掉了最后一层，用vit的倒数第二层的输出作为图片特征，实验证明这样效果会好一些；

输入的图片是224×224；

16张A100(40G)，第一阶段训练6天，第二阶段训练3天。

