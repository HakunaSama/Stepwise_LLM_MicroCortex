Tensor是pytorch中最重要的概念了，

pytorch把对数据的存储和操作都封装在Tensor里，

pytorch中的模型训练的输入输出数据、模型的参数都是用tensor来表示的，

tensor在操作方面和NumPy和ndarray很类似，不同的是tensor还实现了像gpu计算加速自动求导等pytorch核心功能；

tensor是pytorch里对多维数组的表示，可以用它表示标量，也可以用来表示向量1维，也可以表示矩阵，也可以表示高维张量，

![image-20250722170112947](./assets/image-20250722170112947.png)

怎么创建一个tensor呢？最常见的创建tensor的方法是通过torch.tensor方法来创建，这个方法的输入有一个data参数是必填参数，可以是python中的标量比如int或者float这种类型的，也可以是python中的列表或者元组，pytorch也支持用numpy中的ndarray来创建一个tensor，

![image-20250722170405845](./assets/image-20250722170405845.png)

在创建tensor时，pytorch会根据你传入的数据自动来推断tensor的类型，也可以手动指定类型，

pytorch中的数据类型主要有：

整数型：torch.unint8无符号8位整数、torch.int32、torch.int64默认的整数类型

浮点型：torch.float16、torch.bfloat16专门为模型训练设计的16位浮点数、torch.float32默认的浮点数类型、torch.float64

布尔型：torch.bool

在pytorch中使用最广泛的就是浮点型的tensor，其中torch.float32称为全精度，torch.float16和torch.bfloat16称为半精度，一般情况下模型的训练是在全精度下进行的，如果采用混合精度训练的话，会在某些计算过程中采用半精度计算，混合精度计算会节省显存占用以及提高训练速度，

pytorch中没有字符串类型，因为tensor主要关注于数值类型，并不需要支持字符串类型；

bool类型在pytorch中可以进行高效的索引选择，比如bool类型的tensor在进行索引操作，示例如下：

```python
x=torch.tensor([1,2,3,4,5])
mask=x>2 # 生成bool掩码
print(mask)
# tensor([False,False,True,True,True])

# 用布尔掩码找出大于2的值
filtered_x=x[mask]
print(filtered_x)
# tensor([3,4,5])

# 用布尔掩码选出大于2的值，并赋值为0
x[mask]=0
print(x)
# tensor([1,2,0,0,0])
```

定义一个一维的tensor，其中元素为1到5，然后通过一个布尔表达式，生成一个布尔型的tensor，用这个布尔型的tensor，我们可以用同样形状的tensor进行筛选，它会筛选出对应位置为True的元素，并生成一个一维tensor作为结果，另外还可以用布尔掩码选出同样形状tensor里对应位置为True的元素并进行赋值，比如这里我们把元素值大于2的元素赋值为零

tensor可以在cpu和内存上，也可以在gpu和显存上，在cpu和内存上的tensor会利用cpu进行计算，在gpu和显存上的tensor会利用gpu进行计算，

默认情况下tensor是创建在cpu和内存上，如果你想创建在gpu和显存上的tensor，可以通过指定tensor的device="cuda"来实现：

```
t_gpu=torch.tensor([1,2,3],device="cuda")
```

创建tensor时除了指定每个元素的值外，还可以用随机值或者固定单一值来创建指定形状的tensor：

```python
shape=(2,3)
rand_tensor=torch.rand(shape) # 生成一个从[0,1]均匀抽样的tensor
randn_tensor=torch.randn(shape) # 生成一个从标准正态分布抽样的tensor
ones_tensor=torch.ones(shape) # 生成一个值全为1的tensor
zeors_tensor=torch.zeros(shape) # 生成一个值全为0的tensor
twos_tensor=torch.full(shape,2) # 生成一个值全为2的tensor
```

比如我们指定形状为(2,3)，torch.rand生成一个指定形状的从0到1均匀抽样的tensor，torch.randn生成一个指定形状的从标准正态分布抽样的tensor，torch.ones生成一个指定形状的全为1的tensor，torch.zeros成一个指定形状全为0的tensor，torch.full生成一个指定形状的全为2的tensor；

我们现在知道tensor有几个常用的关键属性，

第一个是tensor的形状，可以通过tensor.shape来查看

第二个是tensor内部元素的类型，可以通过tensor.dtype来查看

第三个是tensor所在的设备，可以通过tensor.device来查看

除此之外tensor还有一个重要的属性：requires_grad是否需要计算梯度，后面我们会详细整理

```python
tensor=torch.rand(3,4)
print(f"Shape of tensor:{tensor.shape}")
print(f"Datatype of tensor:{tensor.dtype}")
print(f"Device tensor is stored on:{tensor.device}")
print(f"Requires grad:{tensor.requires_grad}")
```

在对tensor进行操作的过程中，我们经常要对tensor进行形状的改变，我们介绍一些常见的操作

```python
x=torch.randn(4,4) # 生成一个形状为4*4的矩阵
x=x.reshape(2,8) # 通过reshape操作，可以将4*4的矩阵变成2*8的矩阵
```

首先生成一个形状为4×4的随机矩阵，通过reshape操作将4×4的矩阵改变为2×8的矩阵，也可以改成1×16的矩阵，只要元素的个数保持一致就可以，

可以通过permute方法来交换tensor的维度（也就是转置）：

```python
x=torch.tensor([[1,2,3],
				[4,5,6]])
x_reshape=x.reshape(3,2)
x_transpose=x.permute(1,0)
print("reshape:",x_reshape)
print("permute:",x_transpose)
############################
reshape：tensor([[1,2],
               	 [3,4],
                 [5,6]])
permute：tensor([[1,4],
               	 [2,5],
                 [3,6]])
```

需要注意的是它的作用与reshape不同，reshape是按照元素顺序重新组织维度，permute会改变元素的顺序，对于二维tensor，你也可以调用tensor.t方法进行转置操作。

# unqueeze

有时候你可能需要给tensor增加维度，

```python
x=torch.tensor([[1,2,3],[4,5,6]])
# 扩展第0维
x_0=x.unsqueeze(0)
print(x_0.shape,x_0)
# 扩展第1维
x_1=x.unsqueeze(1)
print(x_1.shape,x_1)
# 扩展第2维
x_2=x.unsqueeze(2)
print(x_2.shape,x_2)
###################################
torch.Size([1,2,3]) tensor([[[1,2,3],
                             [4.5.6]]])
torch.Size([2,1,3]) tensor([[[1,2,3]],
                             [[4,5,6]]])
torch.Size([2,3,1]) tensor([[[1],
                             [2],
                             [3]],
                            [[4],
                             [5],
                             [6]]])
```

比如这里有一个shape为(2,3)的tensor，扩展第0维度，扩展后的shape为123，扩展第1维，扩展后的shape为213，扩展第2维，扩展后的shape为231

## 数学运算

看一下tensor可以进行的运算

```python
a=tensor.ones((2,3))
b=tensor.ones((2,3))

print (a+b) # 逐元素相加
print (a-b) # 逐元素减法
print (a*b) # 逐元素乘法
print (a/b) # 逐元素乘法
print (a@b.t()) # 矩阵乘法
#######################################
tensor([[2.,2.,2.],
        [2.,2.,2.]])
tensor([[0.,0.,0.],
        [0.,0.,0.]])
tensor([[1.,1.,1.],
        [1.,1.,1.]])
tensor([[1.,1.,1.],
        [1.,1.,1.]])
tensor([[3.,3.],
        [3.,3.]])
```

可以对a和b的转置进行矩阵乘法，

## 统计函数

tensor还可以对内部元素进行统计

可以通过tensor.sum()求和、tensor.mean()求均值、 tensor.std()求标准差、 tensor.min()求最小值

除了对所有维度进行统计外，tensor还支持对指定维度进行统计，比如统计每一行的均值，统计每一列的最大值等，tensor对整体所有元素进行统计，比如求均值没有什么问题，但是tensor按照不同的维度进行统计时，却和我们一般的直觉是不同的，我们看个例子：

对于下面这个tensor t1，它的shape为(3,2)，如果我们对t1按照第0个维度（也就是行这个维度）求均值，结果你可能认为是每一行求一个均值，最终结果为[2,2,2]，但是实际结果确实[1,3]，

![image-20250722181431643](./assets/image-20250722181431643.png)

这里的原因是tensor指定的统计的维度，意味着要消灭这个维度，比如指定dim为0意味着统计结果要消灭行这个维度，各个列的值在不同行上进行统计，最终的结果是一个1维tensor，

同理，对于t1.mean(dim=1)，意味着要对不同的行在列上进行统计，最终消灭列这个维度，最终的结果是一个1维的tensor

![image-20250722181832425](./assets/image-20250722181832425.png)

其实对于这里有一个更加容易理解的方式，我们把tensor的各个维度认为是一个编号，那么t1张量就是具有两个编号，一个是1到3，一个是1到2，t1张量所有值的命名就是[i,j]，所以t1张量一共3*2=6个值，那么t1.mean(dim=0)，就是对要消灭1到3的这个编号，也就是对于所有第二个编号相等值求平均，也就是[1,1]、\[2,1\]、\[3,1]求平均，对[1,2]、\[2,2\]、\[3,2]求平均，同理可得，t1.mean(dim=1)就是要消灭j这个编号，那么就把所有i编号相同的值求平均，也就是[1,1]\[1,2]求平均，[2,1]\[2,2]求平均...

如果你想要tensor对某一维度进行统计后保持原来的维度不变，不会消灭统计的维度，你可以指定参数keepdim=True，

![image-20250722211942682](./assets/image-20250722211942682.png)

比如t1.mean(dim=0,keepdim=True)，结果的shape为[1,2]；t1.mean(dim=1,keepdim=True)，结果的shape为[3,1]；

## 索引和切片

和python里的序列数据类似，tensor也支持索引和切片操作，比如：

```python
x=trich.tensor([[1,2,3],[4,5,6]])
print(x[0,1]) # 访问第一行第二个元素
print(x[:,1]) # 访问第二列
print(x[1,:]) # 访问第二行
print(x[:,:2]) # 访问前两列
```

## 广播机制

原则上来说，tensor的所有的逐元素运算都要求两个tensor的形状完全一致，比如对于tensora和tensorb进行逐元素计算，只有tensora的形状和tensorb的形状完全一致时，才能保证tensora的每个元素都有与之对应的tensorb的元素来进行计算

![image-20250722212414730](./assets/image-20250722212414730.png)

但是在实际中，假如我们有一个tensorA，shape为[3,2]，我们想给tensorA的每个元素都加上1，此时我们不必构造一个shape为[3,2]的全1tensor再进行相加，我们可以直接运行tensorA+1，pytorch内部会虚拟扩展出一个shape为[3,2]的tensor，再和tensorA相加，这种机制就是广播，pytorch在进行广播计算时，并不会真的复制数据，而是通过调整张量索引的方式，来实现逐个元素的计算，

更进一步，如果我们有两个tensor：

![image-20250722213150469](./assets/image-20250722213150469.png)

其中t1的shape为[3,2]，t2的shape为[2]，在pytorch中也是可以直接对t1和t2进行按位计算的，t1有3\*2个数据，t2只有2个数据，先将t2转换位1\*2的数据，然后再把t2虚拟复制到3\*2，最后就可以按位操作了，

广播机制的一般原则是：

第一步维度对齐：先检查两个tensor的形状，如果维度个数不同，在短的维度前面补1，使得它们维度个数相同

![image-20250722213642240](./assets/image-20250722213642240.png)

第二步维度扩展：在维度值为1的维度上，通过虚拟复制，让两个tensor的纬度值相等，对上一步维度对齐后的例子分别有：

![image-20250722213739251](./assets/image-20250722213739251.png)

第三步按位进行计算

![image-20250722213809048](./assets/image-20250722213809048.png)

## GPU加速计算

默认创建的tensor是在cpu和内存上，有两种办法把它转移到gpu和显存上：

1.创建时，指定tensor的设备为cuda

```python
t1=torch.randn((2,3),device="cuda")
```

2.通过to函数，将cpu上的tensor转移到GPU上

```python
t1=torch.randn((2,3))
t1=t1.to("cuda")
```

tensor在gpu上进行计算的速度是cpu的几十倍到上百倍，

在pytorch中利用gpu进行模型训练加速的原则如下：

1.把tensor放入cuda中，使用tensor.cuda()或者tensor.to("cuda")，此时该数据的存储和计算都会在gpu上进行

2.把model放入cuda，使用model.cuda()或者model.to("cuda")可以将一个模型移动到gpu上，这实际上是将模型内部的所有可学习参数即parameter，移动到gpu上

3.计算设备一致性，tensor进行计算时，参与计算的所有tensor必须位于同一设备上，否则pytorch会抛出错误

4.计算结果的设备归属，运行结果的tensor会位于参与计算的tensor所在的设备

一般情况下我们利用gpu训练模型时，会把input tensor，label tensor和model移动到gpu上，则整个模型的训练都会在gpu上，因为前向传播时，input tensor会和模型内部参数tensor进行计算，得到模型的output tensor也在gpu上，output tensor和label tensor都在gpu上。计算得到的loss、梯度也就都在gpu上，一句话总结就是：模型和张量需要显示移动到目标设备上，所有参与同一计算的张量必须位于相同设备，计算结果也会保留在该设备上。