假设我们构造了如下的数据

![image-20250723020541533](./assets/image-20250723020541533.png)

这个数据是关于外卖送餐时间的数据，对于送餐时间，影响因素有两个：一个是路上红绿灯的数量lights，一个是饭店距离你的距离，构造数据时我们假设：送餐时间=2*红绿灯数量+0.01\*送餐距离+5，这里的time是用lights和distance严格按照给定参数的线性公式生成的，没有添加误差，

我们希望利用我们构造的数据和随机初始化的线性回归参数，经过训练后能够拟合出我们给定的线性回归的参数：

```python
import torch

# 获取设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 定义inputs和labels
inputs = torch.tensor([[2, 1000], [3, 2000], [2, 500], [1, 800], [4, 3000]], dtype=torch.float, device=device)
labels = torch.tensor([[19], [31], [14], [15], [43]], dtype=torch.float, device=device)

# 用全1初始化权重和截距
w = torch.ones(2, 1, requires_grad=True, device=device)
b = torch.ones(1, requires_grad=True, device=device)

# 定义迭代次数和学习率
epoch = 2000
lr = 0.01

# 进入训练循环
for i in range(epoch):
    outputs = inputs @ w + b
    loss = torch.mean(torch.square(outputs - labels))
    print("loss:", loss.item())
    loss.backward()
    print("w.grad:", w.grad.tolist())
    with torch.no_grad():
        w -= w.grad * lr
        b -= b.grad * lr

    w.grad.zero_()
    b.grad.zero_()
```

我们运行上面的代码来训练一个线性回归模型，会发现loss值非常大，已经超过了float表示的范围

```
w.grad: [[nan], [nan]]
loss: nan
w.grad: [[nan], [nan]]
loss: nan
w.grad: [[nan], [nan]]
loss: nan
w.grad: [[nan], [nan]]
loss: nan
w.grad: [[nan], [nan]]
loss: nan
w.grad: [[nan], [nan]]
loss: nan
w.grad: [[nan], [nan]]
loss: nan
w.grad: [[nan], [nan]]
```

我们尝试减小学习率到0.00000001后

```
w.grad: [[-2.9343621730804443], [0.044042110443115234]]
loss: 7.0693678855896
w.grad: [[-2.9343621730804443], [0.044042110443115234]]
loss: 7.0693678855896
w.grad: [[-2.9343621730804443], [0.044042110443115234]]
loss: 7.0693678855896
w.grad: [[-2.9343621730804443], [0.044042110443115234]]
loss: 7.0693678855896
w.grad: [[-2.9343621730804443], [0.044042110443115234]]
```

发现loss值降低到7左右，就很难再下降了，我们的数据是严格按照线性方程构造的，理论上loss值是可以降到非常接近0的，为什么loss值没有下降到0呢？我们把迭代次数降低到2，然后看一下第一次迭代两个权重的梯度值

```
loss: 2898583.75
w.grad: [[8600.0], [5876040.0]]
loss: 2563587.25
w.grad: [[8087.6083984375], [5526062.5]]
```

可以发现对于lights权重w0的梯度值为8600，对于distance权重w1的梯度值为5876040，w1的梯度值大概是w0梯度值的1000倍，这是因为w1这个权重是作用在distance上的，w0这个权重是作用在lights上的，distance的值大概是lights值的1000倍，作用到最终loss函数上，进行同样的改变，w1的变化对loss值的影响就是w0的1000倍，所以造成了两个权重的梯度值相差了1000倍，初始化时，w0和w1都是1，最终我们希望w0能调整为2，w1能调整到0.01，我们看到w1的梯度非常大，如果学习率稍微大一些，1-学习率乘以梯度值，就远远跨过了需要调整到的0.01，导致loss值超出了float的表示范围，这就是为什么学习率需要设置的很小，为了迁就对w1的调整，学习率必须设置的很小，但是这会导致w0每次调整太少，训练非常慢，这就是为什么当loss降低到7左右就很难再下降了，其根本原因就是对w0和w1的训练，它们共用一个学习率，但是它们对应的feature的取值范围不同，导致它们对于loss函数的影响不同，进而导致它们对loss的梯度的取值范围不同，

如果我们让所有feature的取值范围相同，这样所有的训练参数对于loss函数的影响就相同了，计算得到的梯度都差不多，就可以用统一的学习率来进行调整了，

对于bias而言，它的系数为1，相当于它输入feature大小永远为1，那么我们就把其他feature都调整到1左右，最简单的做法就是让输入feature都除以这个feature的最大值，这样所有的feature的取值都是0到1之间了

```python
import torch

# 获取设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 定义inputs和labels
inputs = torch.tensor([[2, 1000], [3, 2000], [2, 500], [1, 800], [4, 3000]], dtype=torch.float, device=device)
labels = torch.tensor([[19], [31], [14], [15], [43]], dtype=torch.float, device=device)

## 进行归一化
inputs=inputs/torch.tensor([4,3000],device=device)

# 用全1初始化权重和截距
w = torch.ones(2, 1, requires_grad=True, device=device)
b = torch.ones(1, requires_grad=True, device=device)

# 定义迭代次数和学习率
epoch = 2000
lr = 0.1

# 进入训练循环
for i in range(epoch):
    outputs = inputs @ w + b
    loss = torch.mean(torch.square(outputs - labels))
    print("loss:", loss.item())
    loss.backward()
    print("w.grad:", w.grad.tolist())
    with torch.no_grad():
        w -= w.grad * lr
        b -= b.grad * lr

    w.grad.zero_()
    b.grad.zero_()
```

我们尝试一下这样是否可以改进训练的稳定性，通过上面代码的调整，我们就可以给lr设置一个较大的值了

```
loss: 0.006120537407696247
w.grad: [[0.009730910882353783], [-0.007860261015594006]]
loss: 0.006104556377977133
w.grad: [[0.009717559441924095], [-0.007850495167076588]]
loss: 0.006088512949645519
w.grad: [[0.009705353528261185], [-0.007839762605726719]]
loss: 0.00607257429510355
w.grad: [[0.009692002087831497], [-0.007829997688531876]]
loss: 0.006056644022464752
w.grad: [[0.00968170166015625], [-0.007817612960934639]]
```

可以发现训练后loss值非常接近于0了，

实际上在深度学习中更常用的是对特征进行标准化处理，也就是对于每一个feature减去自己的均值再除以自己的标准差，这样就把这个feature转化为均值为0，标准差为1的分布了，在归一化操作中，是对每一个feature除以这个feature所有样本中绝对值的最大值，只有这一个值决定缩放大小，但是这个值很有可能是异常值，相比之下标准化处理会考虑所有样本的分布情况，避免缩放受异常值影响，训练起来会更加稳定，

```python
import torch

# 获取设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 定义inputs和labels
inputs = torch.tensor([[2, 1000], [3, 2000], [2, 500], [1, 800], [4, 3000]], dtype=torch.float, device=device)
labels = torch.tensor([[19], [31], [14], [15], [43]], dtype=torch.float, device=device)

## 计算每个特征的均值和标准差
mean=inputs.mean(dim=0)
std=inputs.std(dim=0)
## 对特征进行标准化
inputs=(inputs-mean)/std

# 用全1初始化权重和截距
w = torch.ones(2, 1, requires_grad=True, device=device)
b = torch.ones(1, requires_grad=True, device=device)

# 定义迭代次数和学习率
epoch = 2000
lr = 0.1

# 进入训练循环
for i in range(epoch):
    outputs = inputs @ w + b
    loss = torch.mean(torch.square(outputs - labels))
    print("loss:", loss.item())
    loss.backward()
    print("w.grad:", w.grad.tolist())
    with torch.no_grad():
        w -= w.grad * lr
        b -= b.grad * lr

    w.grad.zero_()
    b.grad.zero_()
```

```
loss: 3.9472071444723866e-11
w.grad: [[1.1375424264770118e-06], [-3.2413704502687324e-06]]
loss: 3.9472071444723866e-11
w.grad: [[1.1375424264770118e-06], [-3.2413704502687324e-06]]
loss: 3.9472071444723866e-11
w.grad: [[1.1375424264770118e-06], [-3.2413704502687324e-06]]
loss: 3.9472071444723866e-11
w.grad: [[1.1375424264770118e-06], [-3.2413704502687324e-06]]
loss: 3.9472071444723866e-11
w.grad: [[1.1375424264770118e-06], [-3.2413704502687324e-06]]
```

可以看到训练也非常稳定，

有一点要特别注意，假如在训练时对数据做了归一化，那么你一定要记录做归一化时的参数，在对数据进行预测时，首先需要对feature用同样的参数进行归一化，然后再带入模型，得到预测值，

## 为什么归一化不影响模型？

归一化实际改变了数据，为什么不影响训练模型呢？

这是因为归一化仅仅对参数空间进行了可逆的线性变换，模型的理论表达能力不变，不改变数据的本质关系，这一现象类似于“换单位不会影响物理定律”，归一化不会影响深度学习模型的训练结果，因为它只是数据的线性变换，保留了所有的必要信息，模型可以通过权重调整完全补偿这种变换，

严格来说归一化指的是将数据变化调整到[-1，1]或者[0，1]之间，标准化是将数据减去均值除以标准差，但是在机器学习里，都是用Normalization表示，

我们该什么时候对feature数据进行归一化呢？因为对feature进行归一化会让训练更加稳定，且不会带来任何坏处，基本上所有的深度学习的模型都会默认对feature进行归一化操作。

# Batch Normalization和Layer Normalization

在深度学习中我们一般对图片数据进行batch norm，看一下这个问题：

对于pytorch里的一个tensor，shape为[2,3,4,4]，也就是说有两张图片，每个图片有3个通道RGB，每个图片的大小为4×4，如果对这个tensor做batch norm，请问一共会计算几个均值、方差？

答案是3个。

在深度学习中一般对文本数据进行layer norm，看一下这个问题：

对于pytorch里的一个tensor，shape为[2,3,4]，也就是有两条文本，每个文本长度为3，每个token的feature_size为4，如果对这个tensor做layer norm，请问一共会计算几个均值和方差？

答案是2×3=6个。

![image-20250723025749777](./assets/image-20250723025749777.png)

这是我们进行normalization的公式，输入x减去均值，除以标准差，这里加上一个很小值避免除以0，然而进行标准的normalization之后我们还要进行一个仿射变换，也就是乘以$\alpha$再加上$\beta$，这里的$\alpha$和$\beta$都是可学习的参数，

为什么要进行仿射变换呢？因为一般normalization加在激活函数之前，如果不经过仿射变换，我们输出的数据均值为0，方差为1，而在0附近激活函数基本上是一个线性变换，也就失去了激活函数非线性的特性，对于$\alpha$和$\beta$的理解有以下题目：

对于pytorch里的一个tensor，shape为[2,3,4,4]，如果对这个tensor做batch norm，请问$\alpha$和$\beta$的shape是？

答案是[3]

对于pytorch里的一个tensor，shape为[2,3,4]，如果对这个tensor做layer norm，请问$\alpha$和$\beta$的shape是？

答案是[4]

我们看一下代码：

```python
import torch
# 首先定义一个batch norm的input
bn_input=torch.rand((2,3,4,4))
# 定义我们自己的batch norm的方法，
def batch_norm(x:torch.Tensor,eps=1e-05)->torch.Tensor:
    # 首先定义alpha和beta两个可以学习的参数，shape取的都是tensor的第二个维度，也就是3，3个不同的通道
    alpha=torch.nn.Parameter(torch.ones(x.shape[1]))
    beta=torch.nn.Parameter(torch.ones(x.shape[1]))
    # 计算均值和方差，可以看到均值和方差都是对batchsize，图片的宽和图片的高来进行求解的，也就是说我们消灭了batchsize，图片的宽和图片的高的维度，对所有channel编号相同的数值进行计算均值和标准差
    # 最后得到的结果是每一个channel都有一个均值和方差，shape为[3]
    mean=torch.mean(x,dim=(0,2,3),keepdim=True)
    var=torch.var(x,dim=(0,2,3),keepdim=True,unbiased=False)
    # 计算标准的normalization，
    output=(x-mean)/torch.sqrt(var+eps)
    # 对normalization进行仿射变换，就得到了我们最终的batch norm的输出
    output=output-alpha.view(1,-1,1,1)+beta.view(1,-1,1,1)
    return output
# 定义pytorch里面的BatchNorm2d
bn=torch.nn.BatchNorm2d(3)
# 比较我们定义的batch norm和pytorch中的batch norm输出结果是否一致
print("Torch BN output:\n",bn(bn_input))
print("Our BN output:\n",batch_norm(bn_input))


```

我们先看一下pytorch中的batchnorm有几个可学习的参数，可以看到一共两个可学习的参数，一个是bias，一个是weight，分别对应仿射变换中的$\alpha$和$\beta$，里面都有3个可学习的元素，weight的默认值为1，bias的默认值为0，

![image-20250723031925623](./assets/image-20250723031925623.png)

```
Torch BN output:
 tensor([[[[ 0.7127, -0.9981,  0.7601, -0.7373],
          [-1.3657, -1.0886, -1.1878, -0.2665],
          [-0.8195, -0.3825,  1.8944, -0.2484],
          [ 1.4771, -0.8420, -0.3757,  0.9418]],

         [[ 0.2153,  1.1832,  0.7549, -0.6808],
          [-1.4352,  1.1625, -1.2920, -1.5178],
          [ 0.8401,  0.6438, -0.3804,  0.3156],
          [ 0.8357,  1.0672,  1.2384,  0.3645]],

         [[ 0.3120, -0.3072, -1.0525,  0.2221],
          [ 1.0675, -1.1004,  1.0240,  1.5754],
          [-1.0664,  0.6172, -1.3372,  1.1922],
          [-1.1683, -1.1099, -1.3946,  1.2176]]],


        [[[ 0.4542, -0.8843,  0.7264, -1.1486],
          [ 1.2003,  1.1660,  0.3844,  1.4935],
          [-1.3090, -0.2099,  0.5726, -0.1569],
          [ 0.4443, -1.4603, -0.6404,  1.8940]],

         [[ 1.2765, -0.1317,  0.2363,  0.6007],
          [-0.9565, -0.8919, -1.3819,  1.3436],
          [ 0.2683, -1.3141, -1.3349,  0.3179],
          [ 1.6297, -0.5045, -0.9842, -1.4880]],

         [[ 0.8028, -1.4201,  1.0479, -0.5074],
          [-0.4262, -1.0718,  1.5361,  1.2142],
          [ 1.2851, -0.4496,  0.2200,  0.8932],
          [-1.3234, -0.1310,  0.2067, -0.5681]]]],
       grad_fn=<NativeBatchNormBackward0>)
Our BN output:
 tensor([[[[ 0.7127, -0.9981,  0.7601, -0.7373],
          [-1.3657, -1.0886, -1.1878, -0.2665],
          [-0.8195, -0.3825,  1.8944, -0.2484],
          [ 1.4771, -0.8420, -0.3757,  0.9418]],

         [[ 0.2153,  1.1832,  0.7549, -0.6808],
          [-1.4352,  1.1625, -1.2920, -1.5178],
          [ 0.8401,  0.6438, -0.3804,  0.3156],
          [ 0.8357,  1.0672,  1.2384,  0.3645]],

         [[ 0.3120, -0.3072, -1.0525,  0.2221],
          [ 1.0675, -1.1004,  1.0240,  1.5754],
          [-1.0664,  0.6172, -1.3372,  1.1922],
          [-1.1683, -1.1099, -1.3946,  1.2176]]],


        [[[ 0.4542, -0.8843,  0.7264, -1.1486],
          [ 1.2003,  1.1660,  0.3844,  1.4935],
          [-1.3090, -0.2099,  0.5726, -0.1569],
          [ 0.4443, -1.4603, -0.6404,  1.8940]],

         [[ 1.2765, -0.1317,  0.2363,  0.6007],
          [-0.9565, -0.8919, -1.3819,  1.3436],
          [ 0.2683, -1.3141, -1.3349,  0.3179],
          [ 1.6297, -0.5045, -0.9842, -1.4880]],

         [[ 0.8028, -1.4201,  1.0479, -0.5074],
          [-0.4262, -1.0718,  1.5361,  1.2142],
          [ 1.2851, -0.4496,  0.2200,  0.8932],
          [-1.3234, -0.1310,  0.2067, -0.5681]]]], grad_fn=<AddBackward0>)
```

从输出可以看到我们的输出和pytorch的输出是完全一致的，

接下来看一下laynorm：

```python
# 首先定义一个layer norm的input
ln_input=torch.rand((2,3,4))

def layer_norm(x,eps=1e-05)->torch.Tensor:
    # 首先定义alpha和beta两个可以学习的参数，shape取的都是tensor的最后一个维度，也就是4
    alpha=torch.nn.Parameter(torch.ones(x.shape[-1]))
    beta=torch.nn.Parameter(torch.ones(x.shape[-1]))
    # 计算均值和方差，可以看到均值和方差都是对最后一个维度来进行求解的，也就是说我们消灭了feature_size的维度，对所有batchsize和seqidx编号相同的数值进行计算均值和标准差
    # 最后得到的结果是每一个batch的每一个seqidx都有一个均值和方差，shape为[2*3]对应不同的batch和不同seqidx位置上的元素的均值和标准差
    mean=torch.mean(x,dim=-1,keepdim=True)
    var=torch.var(x,dim=-1,keepdim=True,unbiased=False)
    # 计算标准的normalization，
    output=(x-mean)/torch.sqrt(var+eps)
    # 对normalization进行仿射变换，就得到了我们最终的batch norm的输出
    output=output-alpha+beta
    return output

# 定义pytorch里面的BatchNorm2d
ln=torch.nn.LayerNorm(4)
# 比较我们定义的batch norm和pytorch中的batch norm输出结果是否一致
print("Torch LN output:\n",ln(ln_input))
print("Our LN output:\n",layer_norm(ln_input))
```

layernorm中可以学习的参数weight和bias，里面对应的参数每一个是4个，weight默认值为0，bias默认值为1，

还有一个问题：

对batch norm和layer norm它们区分训练状态和推理状态么？

答案是batch norm区分，layer norm不区分，因为batch norm在训练过程中要在每一个batch上去推断整体样本的均值和方差，是通过指数平滑来做到的，而在推理状态，batchnorm会用训练过程中最后得到的均值和方差来进行计算，

但layer norm不需要，layer norm是对每一个token的feature进行均值和方差的计算，不需要依赖于历史统计值。